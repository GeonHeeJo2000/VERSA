"""Wyscout event stream data to SPADL converter."""

import warnings
from typing import Any, Optional, cast

import numpy as np
import numpy.typing as npt
import pandas as pd  # type: ignore
pd.set_option('future.no_silent_downcasting', True)
from pandera.typing import DataFrame
from scipy.optimize import linear_sum_assignment # Hungarian algorithm

import datatools.representation.versa as versa
from . import config as versaconfig
from .base import (
	_fix_clearances,
	_fix_direction_of_play,
	_unify_events,
	shift_with_edge_fix
)

from .schema import VERSASchema
from .config import PRINT_COLS
RAW_PRINT_COLS = ["event_id", "period_id", "milliseconds", "team_id", "player_id", "type_name", "subtype_name", "tags", "event_types",
				  "start_x", "start_y", "end_x", "end_y"]

wyscout_tag_dict = {
	101: "goal",
	102: "own_goal",
	301: "assist",
	302: "key_pass",
	1901: "counter_attack",
	401: "left_foot",
	402: "right_foot",
	403: "head/body",
	1101: "direct",
	1102: "indirect",
	2001: "dangerous_ball_lost",
	2101: "blocked",
	801: "high",
	802: "low",
	1401: "interception",
	1501: "clearance",
	201: "opportunity",
	1301: "feint",
	1302: "missed_ball",
	501: "free_space_right",
	502: "free_space_left",
	503: "take_on_left",
	504: "take_on_right",
	1601: "sliding_tackle",
	601: "anticipated",
	602: "anticipation",
	1701: "red_card",
	1702: "yellow_card",
	1703: "second_yellow_card",
	1201: "position_goal_low_center",
	1202: "position_goal_low_right",
	1203: "position_goal_mid_center",
	1204: "position_goal_mid_left",
	1205: "position_goal_low_left",
	1206: "position_goal_mid_right",
	1207: "position_goal_high_center",
	1208: "position_goal_high_left",
	1209: "position_goal_high_right",
	1210: "position_out_low_right",
	1211: "position_out_mid_left",
	1212: "position_out_low_left",
	1213: "position_out_mid_right",
	1214: "position_out_high_center",
	1215: "position_out_high_left",
	1216: "position_out_high_right",
	1217: "position_post_low_right",
	1218: "position_post_mid_left",
	1219: "position_post_low_left",
	1220: "position_post_mid_right",
	1221: "position_post_high_center",
	1222: "position_post_high_left",
	1223: "position_post_high_right",
	901: "through",
	1001: "fairplay",
	701: "lost",
	702: "neutral",
	703: "won",
	1801: "accurate",
	1802: "not_accurate",
}

def convert_to_actions(
	events: pd.DataFrame, 
	sequences: pd.DataFrame, 
	home_team_id: int, 
	xy_fidelity_version: Optional[int] = None,
	shot_fidelity_version: Optional[int] = None,
) -> DataFrame[VERSASchema]:
	"""
	Convert Wyscout events to SPADL actions.

	Parameters
	----------
	events : pd.DataFrame
		DataFrame containing Wyscout events from a single game.
	home_team_id : int
		ID of the home team in the corresponding game.

	Returns
	-------
	actions : pd.DataFrame
		DataFrame with corresponding SPADL actions.

	"""
	#events = pd.concat([events, get_tagsdf(events)], axis=1)
	events["tags"] = events.tags.apply(
		lambda ts: [
			{"id": t["id"], "name": wyscout_tag_dict.get(t["id"])} 
			for t in ts
		]
	)

	# TODO: remove duel in versa. but duel has detailed information about take_on (insert_take_ons), tackle (insert_tackles), interception (insert_interceptions).
	# So, After extracting the information, we can remove duel events.
	events = _clean_events(events, remove_event_types=["Interruption"]) 
	events[["start_x", "start_y", "end_x", "end_y"]] = events.positions.apply(
		lambda pos: _convert_locations(pos)
	).astype(float)
	events = create_shot_coordinates(events)
	events = events.drop(columns=["positions"])

	#events["pair_id"] = np.nan
	#events = _find_duel_pairs(events) # TODO: remove duel in versa.

	events["event_types"] = [{} for _ in range(len(events))] # placeholder for event types.
	events[["relative_event_id", "relative_milliseconds", "relative_team_id", "relative_player_id"]] = np.nan, np.nan, np.nan, np.nan
	
	# Two types of events are recorded as separate events in Wyscout.
	events = insert_interceptions(events)
	events = insert_interventions(events)
	events = insert_own_goals(events)
	events = insert_take_ons(events)
	events = insert_tackles(events)
	
	events = convert_offsides(events)
	events = convert_pauses(events)
	events = convert_touches(events)
	events = convert_save_attempts(events)
	events = convert_goalkeeper_leaving_line(events) 
	
	events = _fix_results(events)
	
	actions = pd.DataFrame()
	actions["game_id"] = events.game_id
	actions["original_event_id"] = events.event_id
	actions["period_id"] = events.period_id
	actions["time_seconds"] = (events.milliseconds / 1000).astype(float)
	
	actions["team_id"] = events.team_id
	actions["player_id"] = events.player_id
	
	actions["relative_event_id"] = events.relative_event_id
	actions["relative_time_seconds"] = (events.relative_milliseconds / 1000).astype(float)
	actions["relative_team_id"] = events.relative_team_id
	actions["relative_player_id"] = events.relative_player_id

	# x is from left to right in Wyscout
	actions["start_x"] = (events.start_x * versaconfig.field_length / 100).clip(0, versaconfig.field_length)
	actions["end_x"] = (events.end_x * versaconfig.field_length / 100).clip(0, versaconfig.field_length)

	# y is from top to bottom in Wyscout -> convert to bottom to top
	actions["start_y"] = ((100 - events.start_y) * versaconfig.field_width / 100).clip(0, versaconfig.field_width)
	actions["end_y"] = ((100 - events.end_y) * versaconfig.field_width / 100).clip(0, versaconfig.field_width)

	actions[["type_name", "result_name"]] = events.apply(
		lambda row: _parse_event(row), axis=1, result_type="expand"
	)

	actions = actions[actions["type_name"] != "Delete"].reset_index(drop=True)
	actions = actions.groupby("period_id").apply(_unify_events).reset_index(drop=True)
	
	# print("== Actions before conversion to VERSA ==")
	# e_id = 189951660
	# before_margin = 6
	# after_maring = 6
	# print(events[events["event_id"] == e_id])
	# for idx in events[events["event_id"] == e_id].index[:1]:
	# 	print(events.loc[idx-before_margin:idx+after_maring].iloc[:, :-4])
	# 	for i in range(idx-before_margin, idx+after_maring+1):
	# 		print(f"{i}: {events.at[i, 'type_name']} - {events.at[i, 'subtype_name']} - {events.at[i, 'tags']}")
		
	# print("== Events after conversion to VERSA ==")
	# print(actions[actions["original_event_id"] == e_id])
	# for idx in actions[actions["original_event_id"] == e_id].index[:1]:
	# 	print(actions.loc[idx-before_margin:idx+after_maring])
	# asd
 
	actions["type_id"] = actions.type_name.apply(lambda x: versa.actiontypes.index(x))
	
	actions = _fix_direction_of_play(actions, home_team_id)
	actions = _fix_clearances(actions)
	actions = _fix_end_location(actions) # interpolate missing end_location

	actions = actions.reset_index(drop=True)
	actions['action_id'] = range(len(actions))

	return cast(DataFrame[VERSASchema], actions)

def create_shot_coordinates(df_events: pd.DataFrame) -> pd.DataFrame:
	"""Create shot coordinates (estimates) from the Wyscout tags.

	Parameters
	----------
	df_events : pd.DataFrame
		Wyscout event dataframe

	Returns
	-------
	pd.DataFrame
		Wyscout event dataframe with end coordinates for shots
	"""
	shot = df_events.subtype_id.isin([33, 100])
	pas = df_events.type_id == 8

	goal_center_idx = (
		df_events["tags"].apply(lambda tags: any(t["name"] == "position_goal_low_center" for t in tags))
		| df_events["tags"].apply(lambda tags: any(t["name"] == "position_goal_mid_center" for t in tags))
		| df_events["tags"].apply(lambda tags: any(t["name"] == "position_goal_high_center" for t in tags))
	)
	df_events.loc[shot & goal_center_idx, "end_x"] = 100.0
	df_events.loc[shot & goal_center_idx, "end_y"] = 50.0

	goal_right_idx = (
		df_events["tags"].apply(lambda tags: any(t["name"] == "position_goal_low_right" for t in tags))
		| df_events["tags"].apply(lambda tags: any(t["name"] == "position_goal_mid_right" for t in tags))
		| df_events["tags"].apply(lambda tags: any(t["name"] == "position_goal_high_right" for t in tags))
	)
	df_events.loc[shot & goal_right_idx, "end_x"] = 100.0
	df_events.loc[shot & goal_right_idx, "end_y"] = 55.0

	goal_left_idx = (
		df_events["tags"].apply(lambda tags: any(t["name"] == "position_goal_mid_left" for t in tags))
		| df_events["tags"].apply(lambda tags: any(t["name"] == "position_goal_low_left" for t in tags))
		| df_events["tags"].apply(lambda tags: any(t["name"] == "position_goal_high_left" for t in tags))
	)
	df_events.loc[shot & goal_left_idx, "end_x"] = 100.0
	df_events.loc[shot & goal_left_idx, "end_y"] = 45.0

	out_center_idx = df_events["tags"].apply(lambda tags: any(t["name"] == "position_out_high_center" for t in tags)) | df_events["tags"].apply(lambda tags: any(t["name"] == "position_post_high_center" for t in tags))
	df_events.loc[shot & out_center_idx, "end_x"] = 100.0
	df_events.loc[shot & out_center_idx, "end_y"] = 50.0

	out_right_idx = (
		df_events["tags"].apply(lambda tags: any(t["name"] == "position_out_low_right" for t in tags))
		| df_events["tags"].apply(lambda tags: any(t["name"] == "position_out_mid_right" for t in tags))
		| df_events["tags"].apply(lambda tags: any(t["name"] == "position_out_high_right" for t in tags))
	)
	df_events.loc[shot & out_right_idx, "end_x"] = 100.0
	df_events.loc[shot & out_right_idx, "end_y"] = 60.0

	out_left_idx = (
		df_events["tags"].apply(lambda tags: any(t["name"] == "position_out_mid_left" for t in tags))
		| df_events["tags"].apply(lambda tags: any(t["name"] == "position_out_low_left" for t in tags))
		| df_events["tags"].apply(lambda tags: any(t["name"] == "position_out_high_left" for t in tags))
	)
	df_events.loc[shot & out_left_idx, "end_x"] = 100.0
	df_events.loc[shot & out_left_idx, "end_y"] = 40.0

	post_left_idx = (
		df_events["tags"].apply(lambda tags: any(t["name"] == "position_post_mid_left" for t in tags))
		| df_events["tags"].apply(lambda tags: any(t["name"] == "position_post_low_left" for t in tags))
		| df_events["tags"].apply(lambda tags: any(t["name"] == "position_post_high_left" for t in tags))
	)
	df_events.loc[shot & post_left_idx, "end_x"] = 100.0
	df_events.loc[shot & post_left_idx, "end_y"] = 55.38

	post_right_idx = (
		df_events["tags"].apply(lambda tags: any(t["name"] == "position_post_low_right" for t in tags))
		| df_events["tags"].apply(lambda tags: any(t["name"] == "position_post_mid_right" for t in tags))
		| df_events["tags"].apply(lambda tags: any(t["name"] == "position_post_high_right" for t in tags))
	)
	df_events.loc[shot & post_right_idx, "end_x"] = 100.0
	df_events.loc[shot & post_right_idx, "end_y"] = 44.62

	blocked_idx = df_events["tags"].apply(lambda tags: any(t["name"] == "blocked" for t in tags))
	df_events.loc[(shot | pas) & blocked_idx, "end_x"] = df_events.loc[blocked_idx, "start_x"]
	df_events.loc[(shot | pas) & blocked_idx, "end_y"] = df_events.loc[blocked_idx, "start_y"]

	return df_events

def _drop_foul_won(df_actions: pd.DataFrame) -> pd.DataFrame:
	"""
	Foul Won 이벤트 제거
	"""
	foul_won = df_actions[df_actions['type_name'] == 'Foul Won']
	if not foul_won.empty:
		print(f"\nDropping Foul Won actions: {foul_won[PRINT_COLS]}")

	return df_actions[df_actions["type_name"] != "Foul Won"].reset_index(drop=True)

def _fix_end_location(actions):
	for _, period_actions in actions.groupby("period_id"):
		for idx, row in period_actions.iterrows():                 
			if row.type_name in ["Pass_Freekick", "Shot_Freekick", "Pass_Corner", "Shot_Corner", "Penalty Kick", "Throw-In", "Goal Kick"]:
				# 예외 경우: 대부분의 Set Pieces는 Pass or Shot과 동시에 eventype이이 기록되기 때문에 _fix_shot_end_location에서 정의가 가능하다.
				# 그러니 일부 이벤트는 Pass or Shot을 동시에 록하지 않아서 끝 위치가 존재함에도 대체되지가 않는 경우가 존재한다.
				# 또한 Tackle, Duel과 같이 전혀 연관없는 이벤트에도 끝 위치를 기록하는 경우가 존재하므로 이벤트 타입에 따라 끝 위치를 다르게 정의한다
				if pd.isna(row.end_x) or pd.isna(row.end_y):
					if idx < len(period_actions)-1:
						period_actions.at[idx, "end_x"] = period_actions.at[idx + 1, "start_x"]
						period_actions.at[idx, "end_y"] = period_actions.at[idx + 1, "start_y"]
					else:
						period_actions.at[idx, "end_x"] = row.start_x
						period_actions.at[idx, "end_y"] = row.start_y
			elif row.type_name in ["Catch", "Parry", "Aerial Clearance"]:
				# 위 3가지 이벤트는 끝 위치 = 시작 위치 동일
				# Wyscout 데이터에는 끝 위치가 상대 진영 기준으로 기록되어 있으므로 변환 필요
				# period_actions.at[idx, "end_x"] = versaconfig.field_length - row.end_x
				# period_actions.at[idx, "end_y"] = versaconfig.field_width - row.end_y
				# TODO: socceraction repository inverts the coordinates for all keeper saves,
				# but, this logic makes the attacking direction wrong.
				# period_actions.at[idx, "end_x"] = row.end_x
				# period_actions.at[idx, "end_y"] = row.end_y
				period_actions.at[idx, "start_x"] = period_actions.at[idx, "end_x"]
				period_actions.at[idx, "start_y"] = period_actions.at[idx, "end_y"]
			elif row.type_name in ["Own Goal", "Goal", "Goal Conceded"]:
				# 실책/득점이벤트는 끝 위치가 정의되지 않음
				period_actions.at[idx, "end_x"] = row.start_x
				period_actions.at[idx, "end_y"] = row.start_y
			elif row.type_name in ["Duel", "Tackle", "Intervention", "Interception", "Block"]:
				# 수비이벤트는 끝 위치가 정의되지 않음
				period_actions.at[idx, "end_x"] = row.start_x
				period_actions.at[idx, "end_y"] = row.start_y
			elif row.type_name in ["Pass Received", "Cross Received", "Ball Received", "Recovery"]:
				# 볼을 받는 이벤트는 끝 위치가 정의되지 않음
				period_actions.at[idx, "end_x"] = row.start_x
				period_actions.at[idx, "end_y"] = row.start_y
			elif row.type_name in ["Foul", "Error", "Deflection", "Offside", "Pause"]:
				# 끝 위치가 정의되지 않음
				period_actions.at[idx, "end_x"] = row.start_x
				period_actions.at[idx, "end_y"] = row.start_y
			elif row.type_name in ["Take-On"]:
				# 상대방을 돌파하는 이벤트는 끝 위치가 정의되지 않음
				period_actions.at[idx, "end_x"] = row.start_x
				period_actions.at[idx, "end_y"] = row.start_y
			elif row.type_name in ["Carry", "Clearance", "Shot", "Pass", "Cross"]:
				# 별도 처리
				# Carry: 존재함
				# Clearance: _fix_clearances
				# Shot, Pass, Cross: 존재함
				if pd.isna(row.end_x) or pd.isna(row.end_y):
					if idx < len(period_actions) - 1:
						period_actions.at[idx, "end_x"] = period_actions.at[idx+1, "start_x"]
						period_actions.at[idx, "end_y"] = period_actions.at[idx+1, "start_y"]
					else:
						period_actions.at[idx, "end_x"] = row.start_x
						period_actions.at[idx, "end_y"] = row.start_y
			else:
				raise ValueError(f"Unexpected value: {row.type_name}")
			
		actions.update(period_actions)
	return actions

def _fix_results(df_events: pd.DataFrame) -> pd.DataFrame:
	# 1. Wyscout did not provide accurate/not_accurate tag for Goal Kick
	# And, some Pass events also don't have accurate/not_accurate tag.
	df_events = add_unrecorded_pass_result(df_events) 

	# 2. For Pass, Shot, Acceleration (Carry), Clearance, we can define the result based on the tags.
	pass_cond = (df_events["type_name"] == "Pass") & (df_events["event_types"].apply(lambda et: "event_type" not in et.keys())) 
	df_events.loc[pass_cond, "event_types"] = df_events.loc[pass_cond, "tags"].apply(
		lambda tags: next(
			({"event_type": {"id": np.nan, "name": "Pass"}, "outcome": t} for t in tags if t["name"] in ["accurate", "assist", "key_pass", "not_accurate"]),
			 None
		)
	)
	
	# 3. Acceleration Shot, we can define the result based on the tags. But, we need to convert On-Target to Unsuccessful and Off-Target to Goal Miss in versa.
	acceleration_cond = df_events["subtype_name"] == "Acceleration" # Acceleration (Carry) always has accurate in versa.
	df_events.loc[acceleration_cond, "event_types"] = [{"event_type": {"id": np.nan, "name": "Acceleration"}, "outcome": {'id': 1801, 'name': 'accurate'}}] * acceleration_cond.sum()
	
	# 4. For Clearance, we can define the result based on the tags. But, we need to convert On-Target to Unsuccessful and Off-Target to Goal Miss in versa.
	clearance_cond = df_events["subtype_name"] == "Clearance" # Clearance always has accurate in versa.
	df_events.loc[clearance_cond, "event_types"] = [{"event_type": {"id": np.nan, "name": "Clearance"}, "outcome": {'id': 1801, 'name': 'accurate'}}] * clearance_cond.sum()

	# 5. For Shot, we can define the result based on the tags. But, we need to convert On-Target to Unsuccessful and Off-Target to Goal Miss in versa.
	shot_outcome = (
		["goal", "blocked"] +
		[
			"position_goal_high_left", "position_goal_high_center", "position_goal_high_right",
			"position_goal_mid_left", "position_goal_mid_center", "position_goal_mid_right",
			"position_goal_low_left", "position_goal_low_center", "position_goal_low_right",
		] +
		[
			"position_post_high_left", "position_post_high_center", "position_post_high_right",
			"position_post_mid_left", "position_post_mid_right",
			"position_post_low_left", "position_post_low_right",
		] +
		[
			"position_out_high_left", "position_out_high_center", "position_out_high_right",
			"position_out_mid_left", "position_out_mid_right",
			"position_out_low_left", "position_out_low_right",
		]
	)
	shot_cond = df_events["type_name"] == "Shot"
	df_events.loc[shot_cond, "event_types"] = df_events.loc[shot_cond, "tags"].apply(
		lambda tags: next(
			({"event_type": {"id": np.nan, "name": "Shot"}, "outcome": t} for t in tags if t["name"] in shot_outcome),
			 None
		)
	)
	
	# 6. For Foul, we can define the result based on the tags. But, we need to convert yellow_card, second_yellow_card, red_card to Foul Won in versa.
	# Wyscout Dataset don't exist Foul Won event.
	foul_outcomes = ["yellow_card", "second_yellow_card", "red_card"]
	foul_cond = df_events["type_name"] == "Foul"
	df_events.loc[foul_cond, "event_types"] = df_events.loc[foul_cond, "tags"].apply(
		lambda tags: next(
			({"event_type": {"id": np.nan, "name": "Foul"}, "outcome": t} for t in tags if t["name"] in foul_outcomes),
			 {"event_type": {"id": np.nan, "name": "Foul"}, "outcome": {"id": np.nan, "name": "Unsuccessful"}} # Foul은 항상 상대팀에게 유리한 결과를 초래함.
		)
	)

	# 7. For Set Pieces (Shot type. e.g. Free kick shot, Penalty), we can define the result based on the tags.
	freekick_shot_cond = df_events["subtype_name"].isin(["Free kick shot", "Penalty"])
	df_events.loc[freekick_shot_cond, "event_types"] = df_events.loc[freekick_shot_cond, "tags"].apply(
		lambda tags: next(
			({"event_type": {"id": np.nan, "name": "Free Kick"}, "outcome": t} for t in tags if t["name"] in shot_outcome),
			 None
		)
	)
	
	# 8. For Set Pieces (Pass type. e.g. Throw in, Free kick cross), we can define the result based on the tags.
	freekick_pass_outcomes = ["accurate", "not_accurate"]
	freekick_pass_cond = df_events["subtype_name"].isin(["Throw in", "Free kick cross"])
	df_events.loc[freekick_pass_cond, "event_types"] = df_events.loc[freekick_pass_cond, "tags"].apply(
		lambda tags: next(
			({"event_type": {"id": np.nan, "name": "Free Kick"}, "outcome": t} for t in tags if t["name"] in freekick_pass_outcomes),
			 None
		)
	)

	# 9. For Set Pieces (Pass or Shot type. e.g. Free kick, Corner), we can define the result based on the tags.
	freekick_pass_or_shot_cond = df_events["subtype_name"].isin(["Free Kick", "Corner"])
	df_events.loc[freekick_pass_or_shot_cond, "event_types"] = df_events.loc[freekick_pass_or_shot_cond, "tags"].apply(
		lambda tags: next(
			({"event_type": {"id": np.nan, "name": "Free Kick"}, "outcome": t} for t in tags if t["name"] in shot_outcome),
				next(
					({"event_type": {"id": np.nan, "name": "Free Kick"}, "outcome": t} for t in tags if t["name"] in freekick_pass_outcomes),
					None
				)
		)
	)

	# 10. For Take-On, we can define the result based on the tags. 
	# Some Take-on events already process the function (insert_take_ons)
	take_on_cond = (df_events["type_name"] == "Take-On") & (df_events["event_types"].isna())
	df_events.loc[take_on_cond, "event_types"] = df_events.loc[take_on_cond, "tags"].apply(
		lambda tags: next(
			({"event_type": {"id": np.nan, "name": "Take-On"}, "outcome": t} for t in tags if t["name"] in ["won", "neutral", "lost"]), 
			next(
				({"event_type": {"id": np.nan, "name": "Take-On"}, "outcome": t} for t in tags if t["name"] in ["accurate", "not_accurate"]),
				None
			)
		)
	)
	
	return df_events
	
def add_unrecorded_pass_result(df_events: pd.DataFrame) -> pd.DataFrame:
	"""
		Goal Kick의 경우, Wyscout 데이터에는 tag가 존재하지 않음.
	"""
	df_events["tags"] = df_events["tags"].astype(object)

	#next_events = shift_with_edge_fix(df_events, shift_value=-1)
	unrecorded_pass_cond = (
		(df_events["subtype_name"] == "Goal kick") | 
		(
			(df_events["type_name"] == "Pass") &
			(df_events["tags"].apply(lambda tags: len(tags) == 0))
		)
	)   
	
	# # accurate 태그 추가
	# df_events.loc[goal_kick_cond & same_team_cond, "tags"] = df_events.loc[goal_kick_cond & same_team_cond, "tags"].apply(
	#     lambda tags: [{"id": 1801, "name": "accurate"}]
	# )

	# # not_accurate 태그 추가
	# df_events.loc[goal_kick_cond & ~same_team_cond, "tags"] = df_events.loc[goal_kick_cond & ~same_team_cond, "tags"].apply(
	#     lambda tags: [{"id": 1802, "name": "not_accurate"}]
	# )
	
	for idx, row in df_events[unrecorded_pass_cond].iterrows():
		next_on_ball = df_events[
			(df_events["type_name"].isin(["Pass", "Cross", "Shot", "Carry", "Clearance"])) &
			(df_events.index > idx) &
			(df_events.index < idx + 10) &
			(df_events.period_id == row.period_id)
		]
		
		if next_on_ball.empty:
			df_events.at[idx, "event_types"] = {"event_type": {"id": np.nan, "name": row.type_name}, "outcome": {"id": 1802, "name": "not_accurate"}}
		else:
			next_on_ball = next_on_ball.iloc[0]
			df_events.at[idx, "event_types"] = {"event_type": {"id": np.nan, "name": row.type_name}, "outcome": {"id": 1801, "name": "accurate"}} if row.team_id == next_on_ball.team_id else {"event_type": {"id": np.nan, "name": row.type_name}, "outcome": {"id": 1802, "name": "not_accurate"}}

	return df_events.reset_index(drop=True)

def _parse_event(row: pd.Series) -> tuple[int, str, str]:
	t = row["type_name"]

	# 각 이벤트 유형에 대한 파서 함수 매핑
	events_mapping = {
		"Pass": _parse_pass_event,
		"Free Kick": _parse_set_piece_event,
		"Take-On": _parse_dribble_event,
		"Others on the ball": _parse_other_event,
		"Foul": _parse_foul_event,
		"Pass Received": _parse_pass_receive_event,
		#"Duel": _parse_duel_event, # TODO: remove duel in versa.
		"Interception": _parse_interception_event,
		"Intervention": _parse_intervention_event,
		"Shot": _parse_shot_event,
		"Own Goal": _parse_own_goal_event,
		"Catch": _parse_catch_event,
		"Parry": _parse_parry_event,
		"Goal Conceded": _parse_goal_conceded_event,
		#"Goalkeeper leaving line": _parse_aerial_clearance_event, # TODO: remove aerial clearance in versa.
		#"Deflection": _parse_deflection_event, # TODO: merge hit, deflection, and block into block in versa.

		"Block": _parse_block_event,
		#"Offside": _parse_offiside_event, # TODO: remove offside in versa.
		"Tackle": _parse_tackle_event,
		"Recovery": _parse_recovery_event,
		"Error": _parse_error_event,
		"Pause": _parse_pause_event,
	}

	# 해당 이벤트 유형에 맞는 파서 함수 호출
	parser = events_mapping.get(t, _parse_event_as_non_action)
	a, r, b = parser(row)

	return a, r

def _parse_deflection_event(row: pd.Series) -> tuple[str, str, str]:
	a = "Deflection"
	r = None
	b = "foot"
	return a, r, b

def _parse_own_goal_event(row: pd.Series) -> tuple[str, str, str]:
	a = "Own Goal"
	r = "Unsuccessful"
	b = "foot"
	return a, r, b

def _parse_offiside_event(row: pd.Series) -> tuple[str, str, str]:
	a = "Offside"
	r = None
	b = "foot"
	return a, r, b

def _parse_block_event(row: pd.Series) -> tuple[str, str, str]:
	a = "Block"
	r = "Successful"
	b = "foot"
	return a, r, b

def _parse_foul_event(row: pd.Series) -> tuple[str, str, str]:
	if row.subtype_name in ["Protest", "Out of game foul", "Late card foul", "Time lost foul"]:
		a = "Delete"
	elif row.subtype_name in ["Hand foul", "Simulation", "Foul", "Violent Foul"]:
		# Violent Foul의 경우, 공과 무관하게 폭력 행위로 인한 파울임.
		# 이후 세트피스가 항상 발생하므로 파울로 간주함.
		a = "Foul"
	else:
		raise ValueError(f"Unknown foul subtype: {row.subtype_name}")
	
	outcome = row.get("event_types", {}).get("outcome", {}).get("name", None)
	if outcome == "yellow_card":
		r = "Yellow_Card"
	elif outcome == "second_yellow_card":
		r = "Second_Yellow_Card"
	elif outcome == "red_card":
		r = "Direct_Red_Card"
	else:
		r = "Unsuccessful"  # 파울은 항상 상대팀에게 유리한 결과를 초래함.
		
	b = "other"
	return a, r, b

def _parse_shot_event(row: pd.Series) -> tuple[str, str, str]:
	a = "Shot"
	
	# 유효슛팅의 경우, accurate 태그가 붙음. versa에서는 골 여부로 성공/실패 판단
	outcome = row.get("event_types", {}).get("outcome", {}).get("name", None)
	if outcome == "goal":
		r = "Goal"
	elif outcome == "blocked":
		r = "Blocked"
	elif outcome in ["position_goal_high_left", "position_goal_high_center", "position_goal_high_right",
						   "position_goal_mid_left", "position_goal_mid_center", "position_goal_mid_right",
						   "position_goal_low_left", "position_goal_low_center", "position_goal_low_right"]:
		r = "Unsuccessful" #"On Target" # TODO: convert On-Target to Unsuccessful in versa.
	elif outcome in ["position_post_high_left", "position_post_high_center", "position_post_high_right",
						   "position_post_mid_left", "position_post_mid_right",
						   "position_post_low_left", "position_post_low_right"]:
		r = "Goal Miss" # "Off Target" # TODO: convert Off-Target to Goal Miss in versa.
	elif outcome in ["position_out_high_left", "position_out_high_center", "position_out_high_right",
						   "position_out_mid_left", "position_out_mid_right",
						   "position_out_low_left", "position_out_low_right"]:
		r = "Unsuccessful"
	else:
		raise ValueError(f"Unknown shot result tags: {row.tags}")
	
	b = "foot"
	return a, r, b

def _parse_set_piece_event(row: pd.Series) -> tuple[str, str, str]:
	outcome = row.get("event_types", {}).get("outcome", {}).get("name", None)
	if row.subtype_name == "Goal kick":
		a = "Goal Kick"
	elif row.subtype_name == "Throw in":
		a = "Throw-In"
	elif row.subtype_name == "Free kick shot":
		a = "Shot_Freekick"
	elif row.subtype_name == "Free kick cross":
		a = "Pass_Freekick"
	elif row.subtype_name == "Free Kick":
		a = "Shot_Freekick" if outcome == "goal" else "Pass_Freekick"
	elif row.subtype_name == "Corner":
		a = "Shot_Corner" if outcome == "goal" else "Pass_Corner"
	elif row.subtype_name == "Penalty":
		a = "Penalty Kick"
	else:
		raise ValueError(f"Unknown set piece subtype: {row.subtype_name}")

	if outcome == "goal":
		r = "Goal"
	elif outcome == "blocked":
		r = "Blocked"
	elif outcome == "accurate":
		r = "Successful"
	elif outcome == "not_accurate":
		r = "Unsuccessful"
	elif outcome in ["position_goal_high_left", "position_goal_high_center", "position_goal_high_right",
						   "position_goal_mid_left", "position_goal_mid_center", "position_goal_mid_right",
						   "position_goal_low_left", "position_goal_low_center", "position_goal_low_right"]:
		r = "Unsuccessful" #"On Target" # TODO: convert On-Target to Unsuccessful in versa.
	elif outcome in ["position_post_high_left", "position_post_high_center", "position_post_high_right",
						   "position_post_mid_left", "position_post_mid_right",
						   "position_post_low_left", "position_post_low_right"]:
		r = "Goal Miss" # "Off Target" # TODO: convert Off-Target to Goal Miss in versa.
	elif outcome in ["position_out_high_left", "position_out_high_center", "position_out_high_right",
						   "position_out_mid_left", "position_out_mid_right",
						   "position_out_low_left", "position_out_low_right"]:
		r = "Unsuccessful"
	else:
		raise ValueError(f"Unknown set piece result tags: {row}")
	
	b = "foot"
	return a, r, b

def _parse_dribble_event(row: pd.Series) -> tuple[str, str, str]:
	a = "Take-On"
	
	outcome = row.get("event_types", {}).get("outcome", {}).get("name", None)
	if outcome in ["won", "accurate"]:
		r = "Successful"
	elif outcome in ["neutral", "lost", "not_accurate"]:
		r = "Unsuccessful"
	else:       
		raise ValueError(f"Unknown dribble result tags: {row.tags}")

	b = "foot"
	return a, r, b

def _parse_tackle_event(row: pd.Series) -> tuple[str, str, str]:
	a = "Tackle"

	outcome = row.get("event_types", {}).get("outcome", {}).get("name", None)
	if outcome in ["won", "neutral"]:
		r = "Successful"
	elif outcome == "lost":
		r = "Unsuccessful"
	else:       
		raise ValueError(f"Unknown tackle result tags: {row.tags}")
	
	b = "foot"
	return a, r, b

def _parse_recovery_event(row: pd.Series) -> tuple[str, str, str]:
	a = "Recovery"
	r = "Successful"
	b = "foot"
	return a, r, b

def _parse_error_event(row: pd.Series) -> tuple[str, str, str]:
	a = "Error"
	r = "Unsuccessful"
	b = "foot"
	return a, r, b

def _parse_pause_event(row: pd.Series) -> tuple[str, str, str]:
	a = "Pause"
	r = "Successful" 
	b = "other"

	return a, r, b

def _parse_duel_event(row: pd.Series) -> tuple[str, str, str]:
	a = "Duel"
	r = "Successful" if any(t["name"] == "accurate" for t in row.tags) else "Unsuccessful"
	b = "foot"
	return a, r, b

def _parse_pass_receive_event(row: pd.Series) -> tuple[str, str, str]:
	a = "Pass Received"
	r = "Successful"
	b = "foot"
	return a, r, b

def _parse_interception_event(row: pd.Series) -> tuple[str, str, str]:
	a = "Interception" 
	r = "Successful"
	b = "foot"
	return a, r, b

def _parse_intervention_event(row: pd.Series) -> tuple[str, str, str]:
	a = "Intervention"
	r = "Successful"
	b = "foot"
	return a, r, b

def _parse_other_event(row: pd.Series) -> tuple[str, str, str]:
	if row.subtype_name == "Acceleration":
		a = "Carry"
	elif row.subtype_name == "Clearance":
		a = "Clearance"
	else:
		raise ValueError(f"Unknown carry subtype: {row.subtype_name}")

	# https://dataglossary.wyscout.com/acceleration/
	# acceleration 이벤트에 실제로 성공/실패 정보가 존재하는데, wyscout 문서에 명시되어 있지 않음.
	# 실제 실패한 사례를 찾아보니 carry를 하고 난 후에 공을 잃어버린 경우가 존재함. ex) carry -> out
	# 이 또한 versa에서는 성공으로 간주함.
	r = "Successful" 
	b = "foot"
	return a, r, b

def _parse_pass_event(row: pd.Series) -> tuple[str, str, str]:
	a = "Cross" if row.subtype_name == "Cross" else "Pass"
	
	outcome = row.get("event_types", {}).get("outcome", {}).get("name", None)
	if outcome in ["accurate", "assist", "key_pass"]:
		r = "Successful"
	elif outcome == "not_accurate":
		r = "Unsuccessful"
	else:       
		raise ValueError(f"Unknown pass result: \n{row.event_types}")

	b = "foot"
	return a, r, b

def _parse_catch_event(row: pd.Series) -> tuple[str, str, str]:
	a = "Catch"
	r = "Successful"
	b = "other"
	return a, r, b

def _parse_parry_event(row: pd.Series) -> tuple[str, str, str]:
	a = "Parry"
	r = "Successful"
	b = "other"
	return a, r, b

def _parse_goal_conceded_event(row: pd.Series) -> tuple[str, str, str]:
	# 골키퍼 이벤트의 유형과 결과를 모두 보고 타입 변환
	a = "Goal Conceded"
	r = "Unsuccessful"
	b = None
	return a, r, b

def _parse_aerial_clearance_event(row: pd.Series) -> tuple[str, str, str]:
	a = "Aerial Clearance"
	r = "Successful"
	b = "other"
	return a, r, b

def _parse_event_as_non_action(row: pd.Series) -> tuple[str, str, str]:
	a = "Delete"
	r = None
	b = "foot"
	return a, r, b

def _convert_locations(positions: list[dict[str, Optional[float]]]) -> pd.Series:
	if len(positions) == 2:  # if less than 2 then action is removed
		start_x, start_y = positions[0]["x"], positions[0]["y"]
		end_x, end_y = positions[1]["x"], positions[1]["y"]
	elif len(positions) == 1:
		start_x, start_y = positions[0]["x"], positions[0]["y"]
		# end_x, end_y = start_x, start_y
		end_x, end_y = np.nan, np.nan # TODO: after fixing end location, we can impute the missing end location with start location or next action's start location.
	else:
		raise ValueError(f"Positions must have length 1 or 2: {positions}")

	return pd.Series([start_x, start_y, end_x, end_y])

def _clean_events(df_events: pd.DataFrame, remove_event_types: list[str]) -> pd.DataFrame:
	"""
	데이터프레임에서 특정 이벤트 타입을 제거하는 함수.

	Parameters
	----------
	df_events : pd.DataFrame
		이벤트 데이터가 포함된 DataFrame.
	remove_event_types : list[str]
		제거할 이벤트 타입 목록.

	Returns
	-------
	pd.DataFrame
		정리된 DataFrame.
	"""
	# `type` 열의 값이 remove_event_types에 포함되지 않은 행만 유지
	df_events = df_events[~df_events["type_name"].isin(remove_event_types)]
	return df_events.reset_index(drop=True)

def _find_duel_pairs(events: pd.DataFrame, time_threshold_ms: int = 3000, distance_threshold: int = 3) -> pd.DataFrame:
	"""
		# Local Matching Algorithm Version: 하나의 듀얼 이벤트를 기준으로 매칭 수행
		# Wyscout에서 Local Matching Algorithm을 사용하는 이유는, 듀얼 이벤트가 특정 시점에 집중적으로 발생하는 경우가 많아 글로벌 매칭 알고리즘은 매칭 정확도가 떨어짐
		# 단순히 시간만 고려해서 매칭하기에는 10개 이상의 듀얼 이벤트가 동시에 발생하는 경우가 존재함. 좌표를 같이 cost로 고려하기에는 스케일이 너무 다름.
		wyscout api: https://dataglossary.wyscout.com/duel/
		Duel: Offensive, Defensive, Aerial Duel, Ground loose ball, Aerial duel이 존재함.
		api 명세서에는 offensive-defensive duel이 pair로 등장한다고 나오지만, 실제 경기 데이터셋은 다른 duel(aerial, loose ball duel)과 pair가 되는 경우도 존재함.
		time_threshold_ms(millisecond=5s): Duel은 항상 1:1 매칭이 성립하지는 않음. 즉, 3명 이상이 동시에 Duel에 참여하는 경우가 존재함.
		따라서, 1vs1 매칭을 수행하는 헝가리안 알고리즘을 적용하되, 매칭된 쌍의 시간차이가 일정 시간 이상인 경우에는 pair_id를 부여하지 않음.
	"""
	def _pair_duel_events(period_group: pd.DataFrame) -> pd.DataFrame:
		team_ids = period_group["team_id"].unique()
		is_duel1 = (
			(period_group["team_id"] == team_ids[0]) &
			(period_group["type_name"] == "Duel")
		)
		is_duel2 = (
			(period_group["team_id"] == team_ids[1]) &
			(period_group["type_name"] == "Duel")
		)

		# drop=False: index를 기준으로 병합 및 정렬
		duel1_events = period_group[is_duel1].reset_index(drop=False) 
		duel2_events = period_group[is_duel2].reset_index(drop=False)
		other_events = period_group[~(is_duel1 | is_duel2)].reset_index(drop=False)

		if duel1_events.empty or duel2_events.empty:
			return period_group

		duel2_events["used"] = False
		for duel1_idx, duel1_row in duel1_events.iterrows():
			candidates = duel2_events[
				(~duel2_events["used"]) &
				(abs(duel2_events["milliseconds"] - duel1_row["milliseconds"]) <= time_threshold_ms) &
				(abs(duel2_events["start_x"] - (100 - duel1_row["start_x"])) <= distance_threshold) &
				(abs(duel2_events["start_y"] - (100 - duel1_row["start_y"])) <= distance_threshold)
			]
			if candidates.empty:
				continue
			# 시간차가 가장 작은 상대 선택
			duel2_idx = candidates.iloc[(candidates["milliseconds"] - duel1_row["milliseconds"]).abs().argmin()]
			duel1_events.at[duel1_idx, "pair_id"] = duel2_idx.event_id
			duel2_events.loc[duel2_events["event_id"] == duel2_idx.event_id, "pair_id"] = duel1_row["event_id"]
			duel2_events.loc[duel2_events["event_id"] == duel2_idx.event_id, "used"] = True

		# Update the original group with paired duel events
		# 주의 사항: 동일한 시점에 발생한 이벤트는 sort_values함수 사용시 순서가 변경될 수 있음
		period_group = pd.concat(
			[other_events, duel1_events, duel2_events.drop(columns=["used"])], 
			axis=0, ignore_index=True, sort=False
			).sort_values("index").drop(columns=["index"]).reset_index(drop=True)
		
		return period_group

	events = events.groupby("period_id").apply(_pair_duel_events)
	return events.reset_index(drop=True)

def insert_interceptions(df_events: pd.DataFrame) -> pd.DataFrame:
	"""Insert interception actions before passes, clearances and dribbles.

	type_id 8: pass
	type_id: 7: Others on the ball
		subtype_id 70: acceleration
		subtype_id 71: clearance
		subtype_id 72: touch (only interceptions)

	This function converts passes (type_id 8), clearances (subtype_id 71) and accelerations (subtype_id 70) 
	that are also interceptions (tag interception) in the Wyscout event data into two separate events, 
	first an interception and then a pass/clearance/acceleration.

	Parameters
	----------
	df_events : pd.DataFrame
		Wyscout event dataframe

	Returns
	-------
	pd.DataFrame
		Wyscout event dataframe in which passes that were also denoted as
		interceptions in the Wyscout notation are transformed into two events
	"""

	df_events_interceptions = df_events[
		(df_events.tags.apply(lambda tags: any((t["name"] == "interception") for t in tags))) & 
		(~df_events.tags.apply(lambda tags: any(t["name"] in ["feint", "missed_ball"] for t in tags))) & # 인터셉션이 실패한 터치인 경우 제외
		(
			(df_events["type_name"] == "Pass") | 
			(df_events["subtype_name"].isin(["Clearance", "Acceleration"]))
		)
	].copy()

	if not df_events_interceptions.empty:
		# df_events_interceptions["tags"] = df_events_interceptions.tags.apply(
		#     lambda tags: [t for t in tags if t["name"] == "interception"]
		# )
		df_events_interceptions["event_types"] = df_events_interceptions.tags.apply(
			lambda tags: next(
				({"event_type": t, "outcome": {"id": np.nan, "name": "Successful"}} for t in tags if t["name"] == "interception"), 
				None
			)
		)
		df_events_interceptions["tags"] = [[] for _ in range(len(df_events_interceptions))] # remove interception tag from original event

		df_events_interceptions[["type_id", "subtype_id"]] = np.nan, np.nan # wyscout에는 interception type_id가 별도로 없음
		df_events_interceptions[["type_name", "subtype_name"]] = "Interception", "Interception"
		df_events_interceptions[["end_x", "end_y"]] = df_events_interceptions[["start_x", "start_y"]].values
		

		df_events = pd.concat([df_events_interceptions, df_events], ignore_index=True)
		df_events = df_events.sort_values(["period_id", "milliseconds"], kind="mergesort")
		df_events = df_events.reset_index(drop=True)

	return df_events

def insert_interventions(df_events: pd.DataFrame) -> pd.DataFrame:
	"""Insert interception actions before passes, clearances and dribbles.

	type_id 8: pass
	type_id: 7: Others on the ball
		subtype_id 70: acceleration
		subtype_id 71: clearance
		subtype_id 72: touch (only interceptions)

	This function converts passes (type_id 8), clearances (subtype_id 71) and accelerations (subtype_id 70) 
	that are also interceptions (tag interception) in the Wyscout event data into two separate events, 
	first an interception and then a pass/clearance/acceleration.

	Parameters
	----------
	df_events : pd.DataFrame
		Wyscout event dataframe

	Returns
	-------
	pd.DataFrame
		Wyscout event dataframe in which passes that were also denoted as
		interceptions in the Wyscout notation are transformed into two events
	"""

	intervention_cond = (
		(df_events["type_name"] == "Duel") &
		(df_events["subtype_name"] == "Ground loose ball duel") &
		(df_events.tags.apply(lambda tags: any((t["name"] in ["won", "neutral"]) for t in tags))) # intervention이 성공한 경우에만 intervention 이벤트 삽입
	)
	
	# Duel + Intervention: insert intervention after Duel
	df_events_interventions = df_events[intervention_cond].copy()

	if not df_events_interventions.empty:
		df_events_interventions["event_types"] = df_events_interventions.tags.apply(
			lambda _: {"event_type": {"id": np.nan, "name": "Intervention"}, "outcome": {"id": np.nan, "name": "Successful"}}
		)
		df_events_interventions["tags"] = [[] for _ in range(len(df_events_interventions))] # remove interception tag from original event

		df_events_interventions[["type_id", "subtype_id"]] = np.nan, np.nan # wyscout에는 interception type_id가 별도로 없음
		df_events_interventions[["type_name", "subtype_name"]] = "Intervention", "Intervention"
		df_events_interventions[["end_x", "end_y"]] = df_events_interventions[["start_x", "start_y"]].values
		
		df_events = pd.concat([df_events, df_events_interventions], ignore_index=True)
		df_events = df_events.sort_values(["period_id", "milliseconds"], kind="mergesort")
		df_events = df_events.reset_index(drop=True)

	return df_events

def insert_own_goals(df_events: pd.DataFrame) -> pd.DataFrame:
	"""Insert own goal events before goal events.

	This function converts own goals denoted in the Wyscout event data into two separate events, 
	first an own goal event and then a goal event.

	Parameters
	----------
	df_events : pd.DataFrame
		Wyscout event dataframe

	Returns
	-------
	pd.DataFrame
		Wyscout event dataframe in which goals that were also denoted as
		own goals in the Wyscout notation are transformed into two events
	"""

	# own_goal 태그과 동시에 기록된 다른 tag가 존재하는 경우에도, 오직 own_goal 태그만 남김 
	# ex) own_goal + interception의 경우, interception의 결과가 own_goal이기보다는 
	own_goal_cond = df_events.tags.apply(
		lambda tags: any((t["name"] == "own_goal") for t in tags)
	)
	df_events_own_goals = df_events[own_goal_cond].copy()

	if not df_events_own_goals.empty:
		# df_events_own_goals["tags"] = df_events_own_goals.tags.apply(
		#     lambda tags: [t for t in tags if t["name"] == "own_goal"] 
		# )
		# df_events["tags"] = df_events.tags.apply(
		#     lambda tags: [t for t in tags if t["name"] != "own_goal"] # remove own_goal tag from original event
		# )
		df_events_own_goals["event_types"] = df_events_own_goals.tags.apply(
			lambda tags: next(
				({"event_type": t, "outcome": {"id": np.nan, "name": "UnSuccessful"}} for t in tags if t["name"] == "own_goal"), 
				None
			)
		)
		df_events["tags"] = df_events.tags.apply(
			lambda tags: [t for t in tags if t["name"] != "own_goal"] # remove own_goal tag from original event
		)

		df_events_own_goals[["type_id", "subtype_id"]] = np.nan, np.nan # wyscout에는 own goal type_id가 별도로 없음
		df_events_own_goals[["type_name", "subtype_name"]] = "Own Goal", "Own Goal"
		df_events_own_goals[["end_x", "end_y"]] = df_events_own_goals[["start_x", "start_y"]].values

		df_events = pd.concat([df_events, df_events_own_goals], ignore_index=True)
		df_events = df_events.sort_values(["period_id", "milliseconds"], kind="mergesort")
		df_events = df_events.reset_index(drop=True)

	return df_events

def insert_take_ons(df_events: pd.DataFrame) -> pd.DataFrame:
	"""Insert take-on events before dribble events.
	# https://www.fifatrainingcentre.com/en/resources-tools/football-language/in-possession/distributing-the-ball/ball-progression/step-in/index.php
	This function converts dribbles (type_id 7, subtype_id 70) that are also take-ons (tag take_on_left or take_on_right) 
	in the Wyscout event data into two separate events, first a take-on and then a dribble.

	Parameters
	----------
	df_events : pd.DataFrame
		Wyscout event dataframe

	Returns
	-------
	pd.DataFrame
		Wyscout event dataframe in which dribbles that were also denoted as
		take-ons in the Wyscout notation are transformed into two events
	"""

	# 1. Duel + Take-on: insert take-on after Duel
	take_on_cond = (
		(df_events["type_name"] == "Duel") &
		(df_events["subtype_name"] == "Ground attacking duel") & # Ground defending duel = Dribble Past 제외.
		(df_events.tags.apply(lambda tags: any((t["name"] in ["take_on_left", "take_on_right", "free_space_left", "free_space_right"]) for t in tags)))
	)
	df_events_take_ons = df_events[take_on_cond].copy()
	
	if not df_events_take_ons.empty:
		# df_events_take_ons["tags"] = df_events_take_ons.tags.apply(
		#     lambda tags: [t for t in tags if t["name"] in ["take_on_left", "take_on_right", "accurate", "not_accurate"]]
		# )
		df_events_take_ons["event_types"] = df_events_take_ons.tags.apply(
			lambda tags: next(
				({"event_type": {"id": np.nan, "name": "Take-On"}, "outcome": t} for t in tags if t["name"] in ["won", "neutral", "lost"]), 
				next(
					({"event_type": {"id": np.nan, "name": "Take-On"}, "outcome": t} for t in tags if t["name"] in ["accurate", "not_accurate"]),
					None
				)
			)
		)
		df_events_take_ons[["type_id", "subtype_id"]] = np.nan, np.nan # wyscout에는 take-on type_id가 별도로 없음
		df_events_take_ons[["type_name", "subtype_name"]] = "Take-On", "Take-On"
		df_events_take_ons[["end_x", "end_y"]] = df_events_take_ons[["start_x", "start_y"]].values

		df_events = pd.concat([df_events_take_ons, df_events], ignore_index=True)
		df_events = df_events.sort_values(["period_id", "milliseconds"], kind="mergesort")
		df_events = df_events.reset_index(drop=True)
	
	# 2. Take-on + Pass: insert take-on before Pass
	take_on_cond = (
		(df_events["type_name"] == "Pass") &
		(df_events.tags.apply(lambda tags: any((t["name"] in ["take_on_left", "take_on_right", "free_space_left", "free_space_right"]) for t in tags)))
	)
	df_events_take_ons = df_events[take_on_cond].copy()
	if not df_events_take_ons.empty:
		# df_events_take_ons["tags"] = df_events_take_ons.tags.apply(
		#     lambda tags: [t for t in tags if t["name"] in ["take_on_left", "take_on_right", "accurate", "not_accurate"]]
		# )
		df_events_take_ons["event_types"] = df_events_take_ons.tags.apply(
			lambda tags: next(
				({"event_type": {"id": np.nan, "name": "Take-On"}, "outcome": t} for t in tags if t["name"] in ["won", "neutral", "lost"]), 
				next(
					({"event_type": {"id": np.nan, "name": "Take-On"}, "outcome": t} for t in tags if t["name"] in ["accurate", "not_accurate"]),
					None
				)
			)
		)
		df_events_take_ons[["type_id", "subtype_id"]] = np.nan, np.nan # wyscout에는 take-on type_id가 별도로 없음
		df_events_take_ons[["type_name", "subtype_name"]] = "Take-On", "Take-On"
		df_events_take_ons[["end_x", "end_y"]] = df_events_take_ons[["start_x", "start_y"]].values

		df_events = pd.concat([df_events_take_ons, df_events], ignore_index=True)
		df_events = df_events.sort_values(["period_id", "milliseconds"], kind="mergesort")
		df_events = df_events.reset_index(drop=True)
	
	return df_events

def insert_tackles(df_events: pd.DataFrame) -> pd.DataFrame:
	"""Insert tackle events before duel events.
	This function converts duels (type_id 9) that are also tackles (tag sliding_tackle) 
	in the Wyscout event data into two separate events, first a tackle and then a duel.

	Parameters
	----------
	df_events : pd.DataFrame
		Wyscout event dataframe

	Returns
	-------
	pd.DataFrame
		Wyscout event dataframe in which duels that were also denoted as
		tackles in the Wyscout notation are transformed into two events
	"""

	tackle_cond = (
		(df_events["type_name"] == "Duel") &
		(df_events.tags.apply(lambda tags: any((t["name"] == "sliding_tackle") for t in tags))) # sliding tackle의 모든 결과 포함하여 tackle 이벤트 삽입
	)

	# Duel + Tackle: insert tackle after Duel
	df_events_tackles = df_events[tackle_cond].copy()

	if not df_events_tackles.empty:
		# df_events_tackles["tags"] = df_events_tackles.tags.apply(
		#     lambda tags: [t for t in tags if t["name"] in ["sliding_tackle", "accurate", "not_accurate"]]
		# )
		df_events_tackles["event_types"] = df_events_tackles.tags.apply(
			lambda tags: next(
				({"event_type": {"id": np.nan, "name": "Tackle"}, "outcome": t} for t in tags if t["name"] in ["won", "neutral", "lost"]), 
				None
			)
		)
		df_events_tackles[["type_id", "subtype_id"]] = np.nan, np.nan # wyscout에는 tackle type_id가 별도로 없음
		df_events_tackles[["type_name", "subtype_name"]] = "Tackle", "Tackle"
		df_events_tackles[["end_x", "end_y"]] = df_events_tackles[["start_x", "start_y"]].values

		df_events = pd.concat([df_events, df_events_tackles], ignore_index=True)
		df_events = df_events.sort_values(["period_id", "milliseconds"], kind="mergesort")
		df_events = df_events.reset_index(drop=True)

	return df_events

def convert_offsides(df_events: pd.DataFrame) -> pd.DataFrame:
	"""Convert Wyscout Offside events to VERSA actions.
		Offside -> Foul
	"""

	offside_cond = df_events["type_name"] == "Offside"

	df_events.loc[offside_cond, ["type_id", "subtype_id"]] = np.nan, np.nan
	df_events.loc[offside_cond, ["type_name", "subtype_name"]] = "Foul", "Foul"
	df_events.loc[offside_cond, "event_types"] = [{"event_type": {"id": np.nan, "name": "Foul"}, "outcome": {"id": np.nan, "name": "Offside"}}] * df_events[offside_cond].shape[0]

	return df_events.reset_index(drop=True)    

def convert_touches(df_events: pd.DataFrame) -> pd.DataFrame:
	"""Convert Wyscout Touch events to VERSA actions.
	# https://dataglossary.wyscout.com/touch/
		### 상세 설명 

		* Touch(터치) 는 의도적인 터치와 비의도적인 터치 모두에 태그될 수 있습니다. 예를 들어, 볼 디플렉션(공의 굴절) 같은 상황(자책골 포함)도 이에 해당합니다. 
		* 다른 액션이 없는 경우, 선수가 공을 받아 상당한 거리 동안 컨트롤하며 이동할 때(예: Progressive run) `Touch`가 태그됩니다. -> 드리블 변환
		* 선수가 페널티 지역 라인이나 센터 라인을 넘을 때, 중요한 구역에서의 움직임을 표시하기 위해 `Touch`가 태그됩니다. -> 제거
		* 패스의 방향이 바뀌는 경우(앞뒤 전환 등), 그 지점을 나타내기 위해 `Touch`가 태그됩니다. -> 패스 변환

		------------------

		### 속성 (Attributes)

		* Missed: No / Missed (API tagId: 1302) / Dummy (API tagId: 1301)
		* Missed 터치는, 공을 터치하려다 실패한 시도를 의미하며 “missed ball”로 태그됩니다. -> 제거
		* Dummy miss는 선수가 의도적으로 공을 건드리지 않고, 동료에게 공을 가게 하거나 수비수를 속이려는 상황에서 사용됩니다. -> 제거

  
	1. 공을 터치하지 못한 경우: feint, missed_ball 태그가 있는 경우, 제거. card를 받는 경우 핸드볼 파울이 이어서 발생하므로 handball_foul만 남기고 touch 제거
	2. 인터셉션인데, 루즈볼 상황을 발생시킨 경우: dangerous_ball_lost(or assist) + interception 태그가 모두 있는 경우, intervention으로 변환
	Parameters
	----------
	df_events : pd.DataFrame
		Wyscout event dataframe

	Returns
	-------
	pd.DataFrame
		Wyscout event dataframe with Touch events converted to SPADL actions.
	"""

	# 실패한 receive(feint, missed_ball): 공을 터치하지 않은 경우, VERSA에 포함되지 않음
	failed_touch_cond = (
		(df_events.subtype_name == "Touch") & 
		(
			(df_events.tags.apply(lambda tags: any(t["name"] in ["feint", "missed_ball", "yellow_card", "red_card"] for t in tags))) | # failed touch인 경우 제거
			(df_events.tags.apply(lambda tags: len(tags) == 1) & df_events.tags.apply(lambda tags: any(t["name"] == "dangerous_ball_lost" for t in tags))) # only dangerous_ball_lost tag인 경우 제외
		)   
	)
	df_events = df_events[~failed_touch_cond].reset_index(drop=True)
	df_events_carry = []
	touch_cond = df_events.subtype_name == "Touch"
	drop_idx = []
	for idx, row in df_events[touch_cond].iterrows():
		prev_on_ball = df_events[
			(df_events["type_name"].isin(["Pass", "Pass Received", "Recovery", "Free Kick", 
                                 "Shot", "Others on the ball", "Take-On", "Intervention", "Block", "Pause"])) &
			(df_events["period_id"] == row["period_id"]) &
			(df_events.index < idx) &
			(df_events.index >= max(0, idx - 10)) # look back up to 5 events for the previous on-ball action
		]
		next_on_ball = df_events[
			(df_events["type_name"].isin(["Pass", "Pass Received", "Recovery", "Free Kick", "Shot", "Others on the ball", "Take-On"])) &
			(df_events["period_id"] == row["period_id"]) &
			(df_events.index > idx) &
			(df_events.index <= min(idx + 10, len(df_events) - 1)) # look forward up to 5 events for the next on-ball action
		]
		
		if prev_on_ball.empty:
			drop_idx.append(idx)
			continue
			#raise ValueError(f"No previous on-ball action found for Touch event at index {idx}.\n{row}\n{df_events.loc[idx-5:idx+3]}")
		else:
			prev_on_ball = prev_on_ball.iloc[-1] # get the most recent on-ball action
		
		# key_pass_cond, assist_cond: touch가 패스로 연결된 경우
		key_pass_cond = (
			row.tags and 
			any(t["name"] == "key_pass" for t in row.tags)
		)
		assist_cond = (
			row.tags and 
			any(t["name"] == "assist" for t in row.tags)
		)
		
		# receive_cond : teammate가 pass를 받은 경우
		receive_cond = (
				(
				(prev_on_ball.type_name == "Pass") and 
				(prev_on_ball.team_id == row.team_id) and
				(prev_on_ball.player_id != row.player_id)
			) or
			(
				(prev_on_ball.type_name == "Free Kick") and 
				(prev_on_ball.subtype_name != "Free kick shot") and
				(prev_on_ball.team_id == row.team_id) and
				(prev_on_ball.player_id != row.player_id)
			)
		)
		
		# block_cond: 실패한 pass / shot을 touch한 후 공을 이어나가지 못한 경우
		block_cond = (
			(prev_on_ball.type_name == "Shot") or
			(prev_on_ball.subtype_name == "Free kick shot") or
			(
				(prev_on_ball.type_name == "Pass") and 
				(prev_on_ball.team_id != row.team_id) and
				(not next_on_ball.empty) and 
				(
					(next_on_ball.iloc[0].player_id != row.player_id) or
					(next_on_ball.iloc[0].type_name == "Free Kick") # free kick은 공을 이어나가는 행동이 아님
				)
			) or
			(
				(prev_on_ball.type_name == "Free Kick") and 
				(prev_on_ball.subtype_name != "Free kick shot") and
				(prev_on_ball.team_id != row.team_id) and
				(not next_on_ball.empty) and 
				(
					(next_on_ball.iloc[0].player_id != row.player_id) or
					(next_on_ball.iloc[0].type_name != "Free Kick") # free kick은 공을 이어나가는 행동이 아님
				)
			) or
			(
				(prev_on_ball.type_name in ["Intervention", "Block"]) and
				(not next_on_ball.empty) and
				(
					(next_on_ball.iloc[0].player_id != row.player_id) or
					(next_on_ball.iloc[0].type_name == "Free Kick") # free kick은 공을 이어나가는 행동이 아님
				)
			) or 
			(
				(prev_on_ball.type_name == "Others on the ball") and
				(prev_on_ball.subtype_name == "Clearance") and
				(not next_on_ball.empty) and
				(
					(next_on_ball.iloc[0].player_id != row.player_id) or
					(next_on_ball.iloc[0].type_name == "Free Kick") # free kick은 공을 이어나가는 행동이 아님
				)
			)
		)
		
		# 실패한 pass / shot을 touch한 후 공을 이어나간 경우.
		recovery_cond = (
			(
				(prev_on_ball.type_name == "Pass") and
				(prev_on_ball.team_id != row.team_id) and
				(not next_on_ball.empty) and
				(next_on_ball.iloc[0].player_id == row.player_id) and
				(next_on_ball.iloc[0].type_name != "Free Kick") # free kick은 공을 이어나가는 행동이 아님
			) or
			(
				(prev_on_ball.type_name == "Free Kick") and
				(prev_on_ball.subtype_name != "Free kick shot") and
				(prev_on_ball.team_id != row.team_id) and
				(not next_on_ball.empty) and
				(next_on_ball.iloc[0].player_id == row.player_id) and
				(next_on_ball.iloc[0].type_name != "Free Kick") # free kick은 공을 이어나가는 행동이 아님
			) or
			(
				(prev_on_ball.type_name in ["Intervention", "Block"]) and
				(not next_on_ball.empty) and
				(next_on_ball.iloc[0].player_id == row.player_id) and
				(next_on_ball.iloc[0].type_name != "Free Kick") # free kick은 공을 이어나가는 행동이 아님
			) or
			(
				(prev_on_ball.type_name == "Others on the ball") and
				(prev_on_ball.subtype_name == "Clearance") and
				(not next_on_ball.empty) and
				(next_on_ball.iloc[0].player_id == row.player_id) and
				(next_on_ball.iloc[0].type_name != "Free Kick") # free kick은 공을 이어나가는 행동이 아님
			) or
			(
				prev_on_ball.type_name == "Pause"
			)
		)
		
		# carry_cond: 기존 on-ball 선수가 공을 이어나가는 행동을 한 경우.
		carry_cond = (
			(
				(prev_on_ball.type_name == "Others on the ball") and
				(prev_on_ball.subtype_name == "Acceleration") and
				(prev_on_ball.player_id == row.player_id)
			) or
			(
				(prev_on_ball.type_name in ["Take-On", "Pass Received", "Recovery"]) and
				(prev_on_ball.player_id == row.player_id)
			)
		)

		# intervention_cond: 기존 on-ball 선수가 공을 이어나가지 못한 경우.
		intervention_cond = (
			(
				(prev_on_ball.type_name == "Others on the ball") and
				(prev_on_ball.subtype_name == "Acceleration") and
				(prev_on_ball.team_id != row.team_id)
			) or
			(
				(prev_on_ball.type_name in ["Take-On", "Pass Received", "Recovery"]) and
				(prev_on_ball.team_id != row.team_id)
			)
		)

		if key_pass_cond or assist_cond:
			df_events.loc[idx, ["type_id", "subtype_id", "type_name", "subtype_name"]] = np.nan, np.nan, "Pass", "Simple pass"
			df_events.at[idx, "event_types"] = {"event_type": {"id": np.nan, "name": "Pass"}, "outcome": {"id": np.nan, "name": "accurate"}}   
		elif receive_cond:
			df_events.loc[idx, ["type_id", "subtype_id", "type_name", "subtype_name"]] = np.nan, np.nan, "Pass Received", "Pass Received"
			df_events.at[idx, "event_types"] = {"event_type": {"id": np.nan, "name": "Pass Received"}, "outcome": {"id": np.nan, "name": "Successful"}}
			
			df_events.loc[prev_on_ball.name, ["relative_event_id", "relative_milliseconds"]] = row.event_id, row.milliseconds
			df_events.loc[prev_on_ball.name, ["relative_team_id", "relative_player_id"]] = row.team_id, row.player_id
		elif block_cond:
			df_events.loc[idx, ["type_id", "subtype_id", "type_name", "subtype_name"]] = np.nan, np.nan, "Block", "Block"
			df_events.at[idx, "event_types"] = {"event_type": {"id": np.nan, "name": "Block"}, "outcome": {"id": np.nan, "name": "Successful"}}
		elif recovery_cond:
			df_events.loc[idx, ["type_id", "subtype_id", "type_name", "subtype_name"]] = np.nan, np.nan, "Recovery", "Recovery"
			df_events.at[idx, "event_types"] = {"event_type": {"id": np.nan, "name": "Recovery"}, "outcome": {"id": np.nan, "name": "Successful"}}
		elif carry_cond:
			# df_events.loc[idx, ["type_id", "subtype_id", "type_name", "subtype_name"]] = np.nan, np.nan, "Delete", "Delete"
			# df_events.at[idx, "event_types"] = {"event_type": {"id": np.nan, "name": "Delete"}, "outcome": {"id": np.nan, "name": "Delete"}}
			df_events.loc[idx, ["type_id", "subtype_id", "type_name", "subtype_name"]] = 7, 70, "Others on the ball", "Acceleration"
			df_events.at[idx, "event_types"] = {"event_type": {"id": np.nan, "name": "Others on the ball"}, "outcome": {"id": np.nan, "name": "Successful"}}
		elif intervention_cond:
			df_events.loc[idx, ["type_id", "subtype_id", "type_name", "subtype_name"]] = np.nan, np.nan, "Intervention", "Intervention"
			df_events.at[idx, "event_types"] = {"event_type": {"id": np.nan, "name": "Intervention"}, "outcome": {"id": np.nan, "name": "Successful"}}
		else:
			df_events.loc[idx, ["type_id", "subtype_id", "type_name", "subtype_name"]] = np.nan, np.nan, "Delete", "Delete"
			df_events.at[idx, "event_types"] = {"event_type": {"id": np.nan, "name": "Delete"}, "outcome": {"id": np.nan, "name": "Delete"}}
			# if not prev_on_ball.empty and prev_on_ball.player_id == row.player_id:
			#     print(f"\n==== Unclassified Touch event at index {idx} (Previous on-ball action by the same player) ====")
			#     df_events.loc[idx, ["type_id", "subtype_id", "type_name", "subtype_name"]] = np.nan, np.nan, "Error", "Error"
			#     df_events.at[idx, "event_types"] = {"event_type": {"id": np.nan, "name": "Error"}, "outcome": {"id": np.nan, "name": "Unsuccessful"}}
			# else:
			#     print(f"\n==== Unclassified Touch event at index {idx} ====")
			#     print(df_events.loc[idx-3:idx+3]) # 주변 이벤트 출력하여 디버깅
			#     raise ValueError(f"Touch event at index {idx} could not be classified into Pass, Pass Received, Block, Recovery, or Carry based on the previous and next on-ball actions.\n{row}")

		if receive_cond or recovery_cond:
			carry_event = row.copy()
			carry_event["type_id"] = 7
			carry_event["subtype_id"] = 70
			carry_event["type_name"] = "Others on the ball"
			carry_event["subtype_name"] = "Acceleration"
			carry_event["event_types"] = {"event_type": {"id": np.nan, "name": "Others on the ball"}, "outcome": {"id": np.nan, "name": "Successful"}}
			df_events_carry.append(pd.DataFrame([carry_event]))

	df_events = df_events[~df_events.index.isin(drop_idx)].reset_index(drop=True)
	if df_events_carry:
		df_events_carry = pd.concat(df_events_carry, ignore_index=True)
		df_events = pd.concat([df_events, df_events_carry], ignore_index=True)
		df_events = df_events.sort_values(["period_id", "milliseconds"], kind="mergesort")
		df_events = df_events.reset_index(drop=True)

	return df_events

def convert_touches1(df_events: pd.DataFrame) -> pd.DataFrame:
	"""Convert Wyscout Touch events to VERSA actions.
	# https://dataglossary.wyscout.com/touch/
		### 상세 설명 

		* Touch(터치) 는 의도적인 터치와 비의도적인 터치 모두에 태그될 수 있습니다. 예를 들어, 볼 디플렉션(공의 굴절) 같은 상황(자책골 포함)도 이에 해당합니다. 
		* 다른 액션이 없는 경우, 선수가 공을 받아 상당한 거리 동안 컨트롤하며 이동할 때(예: Progressive run) `Touch`가 태그됩니다. -> 드리블 변환
		* 선수가 페널티 지역 라인이나 센터 라인을 넘을 때, 중요한 구역에서의 움직임을 표시하기 위해 `Touch`가 태그됩니다. -> 제거
		* 패스의 방향이 바뀌는 경우(앞뒤 전환 등), 그 지점을 나타내기 위해 `Touch`가 태그됩니다. -> 패스 변환

		------------------

		### 속성 (Attributes)

		* Missed: No / Missed (API tagId: 1302) / Dummy (API tagId: 1301)
		* Missed 터치는, 공을 터치하려다 실패한 시도를 의미하며 “missed ball”로 태그됩니다. -> 제거
		* Dummy miss는 선수가 의도적으로 공을 건드리지 않고, 동료에게 공을 가게 하거나 수비수를 속이려는 상황에서 사용됩니다. -> 제거

  
	1. 공을 터치하지 못한 경우: feint, missed_ball 태그가 있는 경우, 제거. card를 받는 경우 핸드볼 파울이 이어서 발생하므로 handball_foul만 남기고 touch 제거
	2. 인터셉션인데, 루즈볼 상황을 발생시킨 경우: dangerous_ball_lost(or assist) + interception 태그가 모두 있는 경우, intervention으로 변환
	Parameters
	----------
	df_events : pd.DataFrame
		Wyscout event dataframe

	Returns
	-------
	pd.DataFrame
		Wyscout event dataframe with Touch events converted to SPADL actions.
	"""

	# 실패한 receive(feint, missed_ball): 공을 터치하지 않은 경우, VERSA에 포함되지 않음
	failed_touch_cond = (
		(df_events.subtype_name == "Touch") & 
		(
			(df_events.tags.apply(lambda tags: any(t["name"] in ["feint", "missed_ball", "yellow_card", "red_card"] for t in tags))) | # failed touch인 경우 제거
			(df_events.tags.apply(lambda tags: len(tags) == 1) & df_events.tags.apply(lambda tags: any(t["name"] == "dangerous_ball_lost" for t in tags))) # only dangerous_ball_lost tag인 경우 제외
		)   
	)
	df_events = df_events[~failed_touch_cond].reset_index(drop=True)

	touch_cond = df_events.subtype_name == "Touch"
	interception_cond = df_events.tags.apply(lambda tags: any(t["name"] == "interception" for t in tags))
	loose_ball_cond = df_events.tags.apply(lambda tags: any(t["name"] in ["dangerous_ball_lost", "assist"] for t in tags))
	key_pass_cond = df_events.tags.apply(lambda tags: any(t["name"] == "key_pass" for t in tags))   
	assist_cond = df_events.tags.apply(lambda tags: any(t["name"] == "assist" for t in tags))
	empty_cond = df_events.tags.apply(lambda tags: len(tags) == 0)

	# Blocked: previouse blocked + interception -> (1) Block / (2) Deflection / (3) Hit
	prev_df_events = shift_with_edge_fix(df_events, shift_value=1)
	prev_block_cond = prev_df_events.tags.apply(lambda tags: any(t["name"] == "blocked" for t in tags))
	prev_shot_cond = prev_df_events.type_name == "Shot"
	same_team_cond = prev_df_events.team_id == df_events.team_id

	# (1) 의도적으로 상대 선수의 슈팅(or 패스)을 막은 경우
	# block_cond = touch_cond & interception_cond & prev_block_cond & ~same_team_cond # intentional touch
	# df_events.loc[block_cond, ["type_id", "subtype_id"]] = np.nan, np.nan
	# df_events.loc[block_cond, ["type_name", "subtype_name"]] = "Block", "Block"

	# # (2) 의도하지 않게 팀원의 슈팅에 터치한 경우
	# deflection_cond = touch_cond & interception_cond & prev_block_cond & same_team_cond & prev_shot_cond # unintentional touch after shot
	# df_events.loc[deflection_cond, ["type_id", "subtype_id"]] = np.nan, np.nan
	# df_events.loc[deflection_cond, ["type_name", "subtype_name"]] = "Deflection", "Deflection"

	# # (3) 의도하지 않게 팀원의 패스에 터치한 경우
	# hit_cond = touch_cond & interception_cond & prev_block_cond & same_team_cond & ~prev_shot_cond # unintentional touch after non-shot
	# df_events.loc[hit_cond, ["type_id", "subtype_id"]] = np.nan, np.nan
	# df_events.loc[hit_cond, ["type_name", "subtype_name"]] = "Deflection", "Deflection"
	
	# TODO: merge (1), (2), (3) into Block in versa.
	block_cond = touch_cond & interception_cond & prev_block_cond
	df_events.loc[block_cond, ["type_id", "subtype_id"]] = np.nan, np.nan
	df_events.loc[block_cond, ["type_name", "subtype_name"]] = "Block", "Block"
	df_events.loc[block_cond, "event_types"] = [{"event_type": {"id": np.nan, "name": "Block"}, "outcome": {"id": np.nan, "name": "Successful"}} for _ in range(block_cond.sum())]

	# 우선 처리된 경우 제외
	# ex) block + intervention 조건이 동시에 만족하는 경우, block으로 우선 처리
	# except_cond = block_cond | deflection_cond | hit_cond
	except_cond = block_cond # TODO: merge (1), (2), (3) into Block in versa, then update except_cond accordingly

	# Intervention: interception + loose_ball situation
	# block이 없는 것 중에서, loose ball 상황을 발생시킨 경우
	intervention_cond = touch_cond & interception_cond & loose_ball_cond & ~except_cond # creating loose ball situation where the player failed to regain possession
	df_events.loc[intervention_cond, ["type_id", "subtype_id"]] = np.nan, np.nan
	df_events.loc[intervention_cond, ["type_name", "subtype_name"]] = "Intervention", "Intervention"
	df_events.loc[intervention_cond, "event_types"] = [{"event_type": {"id": np.nan, "name": "Intervention"}, "outcome": {"id": np.nan, "name": "Successful"}} for _ in range(intervention_cond.sum())]
	except_cond = except_cond | intervention_cond

	# Pass: key_pass or assist without interception
	# block이 우연히 패스로 연결된 경우(except_cond)는 제외
	pass_cond = (
		(touch_cond & key_pass_cond & ~except_cond) | # touch + key pass
		(touch_cond & ~interception_cond & assist_cond & ~except_cond) # touch + assist without interception
	)
	df_events.loc[pass_cond, ["type_id", "subtype_id"]] = 8, 85  # Pass, Simple pass
	df_events.loc[pass_cond, ["type_name", "subtype_name"]] = "Pass", "Simple pass"
	df_events.loc[pass_cond, "event_types"] = [{"event_type": {"id": np.nan, "name": "Pass"}, "outcome": {"id": np.nan, "name": "accurate"}} for _ in range(pass_cond.sum())]
	except_cond = except_cond | pass_cond

	# Interception: interception without loose_ball situation
	new_interception_cond = touch_cond & interception_cond & ~except_cond
	df_events.loc[new_interception_cond, ["type_id", "subtype_id"]] = np.nan, np.nan
	df_events.loc[new_interception_cond, ["type_name", "subtype_name"]] = "Interception", "Interception"
	df_events.loc[new_interception_cond, "event_types"] = [{"event_type": {"id": np.nan, "name": "Interception"}, "outcome": {"id": np.nan, "name": "Successful"}} for _ in range(new_interception_cond.sum())]
	except_cond = except_cond | new_interception_cond

	# Dribble: empty tag or touch without interception
	dribble_cond = (
		(touch_cond & empty_cond) |
		(touch_cond & ~interception_cond & ~except_cond)
	)
	df_events.loc[dribble_cond, ["type_id", "subtype_id"]] = 7, 70  # Others on the ball, Acceleration
	df_events.loc[dribble_cond, ["type_name", "subtype_name"]] = "Others on the ball", "Acceleration"
	df_events.loc[dribble_cond, "event_types"] = [{"event_type": {"id": np.nan, "name": "Others on the ball"}, "outcome": {"id": np.nan, "name": "Successful"}} for _ in range(dribble_cond.sum())]

	if "Touch" in df_events.loc[touch_cond, "subtype_name"].values: # For debugging: if there are still Touch events that were not converted.
		raise ValueError(f"\nEverything (Touch) doesn't work well for touch conversion.\n{df_events[df_events.subtype_name == 'Touch']}")

	return df_events

def convert_pauses(df_events: pd.DataFrame) -> pd.DataFrame:
	"""Convert Wyscout Pause events to VERSA actions.
	Pause -> Others on the ball (subtype: Pause)
	"""

	pause_cond = (
		(df_events["type_name"] == "Pass") &
		(df_events["tags"].apply(lambda tags: any(t["name"] == "fairplay" for t in tags)))
	)

	df_events.loc[pause_cond, ["type_id", "subtype_id"]] = np.nan, np.nan
	df_events.loc[pause_cond, ["type_name", "subtype_name"]] = "Pause", "Pause"
	df_events.loc[pause_cond, "event_types"] = [{} for _ in range(pause_cond.sum())]
	df_events.loc[pause_cond, ["start_x", "start_y"]] = df_events.loc[pause_cond, ["end_x", "end_y"]].values 
	
	return df_events.reset_index(drop=True)

def convert_save_attempts(df_events: pd.DataFrame) -> pd.DataFrame:
	"""Convert Wyscout Save Attempt events to VERSA actions.

	This function converts Wyscout Save Attempt events into VERSA actions.

	Parameters
	----------
	df_events : pd.DataFrame
		Wyscout event dataframe

	Returns
	-------
	pd.DataFrame
		Wyscout event dataframe with Save Attempt events converted to VERSA actions.
	"""

	on_ball_like = ["Pass", "Shot"]
	offside_idx = []
	save_attempt_cond = df_events.type_name == "Save attempt"

	for idx, row in df_events[save_attempt_cond].iterrows():
		goal_cond = any(t["name"] == "goal" for t in row.tags)
		next_on_ball = df_events[(df_events.index > idx) & (df_events["type_name"].isin(on_ball_like))]

		if goal_cond:
			# goal(idx-1) + save_attempt(idx) + offside(idx+1)의 경우도 save attempt(idx)으로 기록하므로 offside(idx+1)를 발생시킨 save attempt(idx)은 제거
			# ex) if shot(not accurate) -> save_attempt(goal) -> offside, shot(not accurate) -> offside
			if (idx+1 < len(df_events)) and (df_events.at[idx+1, "type_name"] == "Offside"):
				offside_idx.append(idx)
			df_events.loc[idx, ["type_id", "subtype_id"]] = np.nan, np.nan
			df_events.loc[idx, ["type_name", "subtype_name"]] = "Goal Conceded", "Goal Conceded"
			df_events.at[idx, "event_types"] = {"event_type": {"id": np.nan, "name": "Goal Conceded"}, "outcome": {"id": np.nan, "name": "UnSuccessful"}}
		elif next_on_ball.empty:
			# Carry / Parry 구분 불가 -> Catch로 처리
			df_events.loc[idx, ["type_id", "subtype_id"]] = np.nan, np.nan
			df_events.loc[idx, ["type_name", "subtype_name"]] = "Catch", "Catch"
			df_events.at[idx, "event_types"] = {"event_type": {"id": np.nan, "name": "Catch"}, "outcome": {"id": np.nan, "name": "Successful"}}
		elif not next_on_ball.empty and next_on_ball.iloc[0].player_id == row.player_id:
			df_events.loc[idx, ["type_id", "subtype_id"]] = np.nan, np.nan
			df_events.loc[idx, ["type_name", "subtype_name"]] = "Catch", "Catch"
			df_events.at[idx, "event_types"] = {"event_type": {"id": np.nan, "name": "Catch"}, "outcome": {"id": np.nan, "name": "Successful"}}
		elif not next_on_ball.empty and next_on_ball.iloc[0].player_id != row.player_id:
			df_events.loc[idx, ["type_id", "subtype_id"]] = np.nan, np.nan
			df_events.loc[idx, ["type_name", "subtype_name"]] = "Parry", "Parry"
			df_events.at[idx, "event_types"] = {"event_type": {"id": np.nan, "name": "Parry"}, "outcome": {"id": np.nan, "name": "Successful"}}
		else:
			raise ValueError(f"\nEverything (Save attempt) doesn't work well for save attempt conversion.\n{df_events[df_events.type_name == 'Save attempt']}")

	if offside_idx:
		print(f"\n[Offside]: Removed offside events at indices {offside_idx} that were preceded by save attempts resulting in goals.\n{df_events.loc[offside_idx]}")

	# goal + offside의 경우도 save attempt으로 기록하므로 offside를 발생시킨 save attempt은 제거
	df_events = df_events.drop(index=offside_idx).reset_index(drop=True)

	return df_events

def convert_goalkeeper_leaving_line(df_events: pd.DataFrame) -> pd.DataFrame:
	"""Convert Wyscout Goalkeeper leaving line events to VERSA actions.

	This function converts Wyscout Goalkeeper leaving line events into VERSA actions.
	Goalkeeper leaving line: An attempt from the part of the goalkeeper to actively play a high Cross or a long aerial pass in the air, either to claim or to punch the ball.
	Parameters
	----------
	df_events : pd.DataFrame
		Wyscout event dataframe

	Returns
	-------
	pd.DataFrame
		Wyscout event dataframe with Goalkeeper leaving line events converted to VERSA actions.
	"""

	save_attempt_cond = df_events.type_name == "Goalkeeper leaving line"

	for idx, row in df_events[save_attempt_cond].iterrows():
		next_on_ball = df_events[
			(df_events["type_name"].isin(["Pass", "Cross", "Shot", "Carry", "Clearance"])) &
			(df_events.index > idx) &
			(df_events.index < idx + 10) &
			(df_events.period_id == row.period_id)
		]
		
		if next_on_ball.empty:
			# Carry / Parry 구분 불가 -> Catch로 처리
			df_events.loc[idx, ["type_id", "subtype_id"]] = np.nan, np.nan
			df_events.loc[idx, ["type_name", "subtype_name"]] = "Catch", "Catch"
			df_events.at[idx, "event_types"] = {"event_type": {"id": np.nan, "name": "Catch"}, "outcome": {"id": np.nan, "name": "Successful"}}
		elif not next_on_ball.empty and next_on_ball.iloc[0].player_id == row.player_id:
			df_events.loc[idx, ["type_id", "subtype_id"]] = np.nan, np.nan
			df_events.loc[idx, ["type_name", "subtype_name"]] = "Catch", "Catch"
			df_events.at[idx, "event_types"] = {"event_type": {"id": np.nan, "name": "Catch"}, "outcome": {"id": np.nan, "name": "Successful"}}
		elif not next_on_ball.empty and next_on_ball.iloc[0].player_id != row.player_id:
			df_events.loc[idx, ["type_id", "subtype_id"]] = np.nan, np.nan
			df_events.loc[idx, ["type_name", "subtype_name"]] = "Parry", "Parry"
			df_events.at[idx, "event_types"] = {"event_type": {"id": np.nan, "name": "Parry"}, "outcome": {"id": np.nan, "name": "Successful"}}
		else:
			raise ValueError(f"\nEverything (Save attempt) doesn't work well for save attempt conversion.\n{df_events[df_events.type_name == 'Save attempt']}")
	
	return df_events