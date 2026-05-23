"""StatsBomb event stream data to VERSA converter."""
import warnings
warnings.simplefilter("ignore", FutureWarning)
from typing import Optional, cast

import numpy as np
import numpy.typing as npt
import pandas as pd
from pandera.typing import DataFrame

from .utils import get_surrounding_statsbomb_events
from . import config as versaconfig
from .base import (
	_fix_clearances,
	_fix_direction_of_play,
	_unify_events,
	shift_with_edge_fix,
)
from .schema import VERSASchema
from .config import PRINT_COLS

def convert_to_actions(
	original_events: pd.DataFrame, 
	sequences: pd.DataFrame, 
	home_team_id: int, 
	xy_fidelity_version: Optional[int] = None,
	shot_fidelity_version: Optional[int] = None,
) -> DataFrame[VERSASchema]:

	"""
	Convert StatsBomb events to VERSA actions.

	Parameters
	----------
	events : pd.DataFrame
		DataFrame containing StatsBomb events from a single game.
	home_team_id : int
		ID of the home team in the corresponding game.
	xy_fidelity_version : int, optional
		Whether low or high fidelity coordinates are used in the event data.
		If not specified, the fidelity version is inferred from the data.
	shot_fidelity_version : int, optional
		Whether low or high fidelity coordinates are used in the event data
		for shots. If not specified, the fidelity version is inferred from the
		data.

	Returns
	-------
	actions : pd.DataFrame
		DataFrame with corresponding VERSA actions.
	"""
	events = original_events.rename(columns={"type_name": "type"})
	actions = pd.DataFrame()

	# Determine xy_fidelity_version and shot_fidelity_version
	# 정밀도 설정 - 1: 정수(1x1), 2: 실수(0.1x0.1)
	# 단순하게 정밀도 1로 설정
	# xy_fidelity_version = 1
	# shot_fidelity_version = 1
	infered_xy_fidelity_version, infered_shot_fidelity_version = _infer_xy_fidelity_versions(
		events
	)
	if xy_fidelity_version is None:
		xy_fidelity_version = infered_xy_fidelity_version
		warnings.warn(
			f"Inferred xy_fidelity_version={infered_xy_fidelity_version}."
			+ " If this is incorrect, please specify the correct version"
			+ " using the xy_fidelity_version argument"
		)
	else:
		assert xy_fidelity_version in [1, 2], "xy_fidelity_version must be 1 or 2"
	if shot_fidelity_version is None:
		if xy_fidelity_version == 2:
			shot_fidelity_version = 2
		else:
			shot_fidelity_version = infered_shot_fidelity_version
			warnings.warn(
				f"Inferred shot_fidelity_version={infered_shot_fidelity_version}."
				+ " If this is incorrect, please specify the correct version"
				+ " using the shot_fidelity_version argument"
			)
	else:
		assert shot_fidelity_version in [1, 2], "shot_fidelity_version must be 1 or 2"

	# event_id = "7e1291d0-90c9-46e5-8641-2ea858bc1384"
	# print(events[events["event_id"] == event_id])
	# #print(events[events["extra"].apply(lambda x: x.get("ball_recovery", {}).get("recovery_failure", False) == True)])
	# # print(events[events["extra"].apply(lambda x: x.get("shot", {}).get("type", {}).get("name", None) == "Free Kick")])
	# for i in events[events["event_id"] == event_id].index:
	# 	print(f"\n==== i = {i}, tags = {events.at[i, 'extra']} ====")
	# 	print(events.loc[i-3:i+7].iloc[:, :13])
	# 	print(events.loc[i-3:i+7].iloc[:, 13:])
	# 	for j in range(i-3, i+8):
	# 		print(f"index {j}: {events.at[j, 'extra']}")
	# asdas

	# 분석에 필요하지 않은 이벤트 제거: https://github.com/statsbomb/open-data/blob/master/doc/StatsBomb%20Open%20Data%20Specification%20v1.1.pdf
	# Bad Behaviour: 항의하는 파울 제거
	events = _clean_events(events, remove_event_types=[
		"Tactical Shift", "Starting XI", "Half Start", "Half End",
		"Substitution", "Player Off", "Player On", "Bad Behaviour",
		"Own Goal For", "Pressure", "Shield", "Error",
		"Camera On", "Camera off", "Dribbled Past",
		#, "Injury Stoppage", "Referee Ball-Drop",
	])

	# TODO: 어드벤테이지 삭제
	# advantage를 검출할 foul_committed_advantage 컬럼 정보가 없으므로 임시 제외
	events = _drop_advantage(events)

	# TODO: spadl에서 추가로 공수한 전처리일 뿐, versa에서도 검출할 수 있음
	# BUT, 그대로 사용하는 이유는 서브타입으로 제공을 하기 때문에 versa에서 오류라고 판단해서는 안됨
	# Pass 이벤트 중 pass_type이 Interception인 경우, Interception -> Pass
	events = _insert_interception_passes(events)
	# Pass 이벤트 중 pass_type이 Recovery인 경우, Recovery -> Pass

	# TODO: spadl에서 추가로 공수한 전처리일 뿐, versa에서도 검출할 수 있음
	# BUT, 그대로 사용하는 이유는 서브타입으로 제공을 하기 때문에 versa에서 오류라고 판단해서는 안됨
	events = _insert_recovery_passes(events)

	# Duel 이벤트 중 duel_type이 Tackle인 경우, Duel -> Tackle
	events = _insert_tackle_duels(events)

	# 50/50과 다르게 Duel은 쌍으로 존재하지 않음
	# TODO: remove duel in versa.
	# events = _insert_duels(events)

	# Own Goal에 의한 Goal Conceded 이벤트 추가
	events = _insert_goal_conceded(events)

	# Offside 이벤트 추가
	events = _insert_offside(events)
	
	# Pause 이벤트 추가: Referee Ball-Drop과 Injury Stoppage 기반으로 삽입
	events = _convert_pause(events)
	
	# Goal keeper 이벤트의 높이 정보 추가 
	# 이유: Aerial Clearance vs Defensive Line Support 판단에 활용
	# TODO: remove Aerial Clearance and Defensive Line Support in versa.
	# events = _add_goalkeeper_height(events)

	# 'unKnown' 패스의 결과 정보를 명확하게 설정
	# 이유: Successful / Unsuccessful 판단에 활용
	events = _add_unknown_pass_outcome(events)

	actions["game_id"] = events.game_id
	actions["original_event_id"] = events["event_id"].apply(lambda id: str(int(id)) if isinstance(id, (int, float)) else str(id))
	actions["period_id"] = events.period_id
	actions["time_seconds"] = pd.to_timedelta(events.timestamp).dt.total_seconds()
	actions["team_id"] = events.team_id
	actions["player_id"] = events.player_id
	actions["type_name"] = events.type
 
	# related_events컬럼 값과 매핑되는 이벤트의 정보로 reactor_player_id와 reactor_team_id 컬럼 추가
	# 매칭 이벤트: Duel, 50/50, Own Goal Against/For, Foul Committed/Won
	actions[["relative_event_id", "relative_time_seconds", "relative_team_id", "relative_player_id"]] = pd.DataFrame(
		events.apply(lambda row: _get_relative_info(row, events), axis=1).tolist(),
		index=events.index,
	)
 
	# pass, shot, carry end location
	end_location = events.apply(_get_end_location, axis=1)

	# convert StatsBomb coordinates to versa coordinates
	actions.loc[events.type == "Shot", ["start_x", "start_y"]] = _convert_locations(
		events.loc[events.type == "Shot", "location"],
		shot_fidelity_version,
	)
	actions.loc[events.type != "Shot", ["start_x", "start_y"]] = _convert_locations(
		events.loc[events.type != "Shot", "location"],
		shot_fidelity_version,
	)
	actions.loc[events.type == "Shot", ["end_x", "end_y"]] = _convert_locations(
		end_location.loc[events.type == "Shot"],
		shot_fidelity_version,
	)
	actions.loc[events.type != "Shot", ["end_x", "end_y"]] = _convert_locations(
		end_location.loc[events.type != "Shot"],
		shot_fidelity_version,
	)
	
	# statsbomb 이벤트 유형을 VERSA 액션 유형으로 변환
	actions[["type_name", "result_name"]] = events.apply(
		lambda row: _parse_event(row), axis=1, result_type="expand"
	)	
	
	# parsing 후 삭제해야 할 이벤트를 제거. parsing 과정까지 필요했기 때문에 사전에 제거하지 않음
	# 주의 사항: type_name 기반으로 필터링을 진행하기 때문에 가장 마지막에 event정보를 사용해야 함 (먼저 제거하면 events과 actions의 인덱스가 맞지 않음)
	actions = actions[actions.type_name != "Delete"].reset_index(drop=True)
	actions = actions.groupby("period_id").apply(_unify_events).reset_index(drop=True) # 이벤트 병합
	
	actions["type_id"] = actions.type_name.apply(lambda x: versaconfig.actiontypes.index(x))
	actions["result_id"] = actions.result_name.apply(lambda x: versaconfig.results.index(x))

	# 홈팀과 원정팀 플레이 방향 고정: 홈팀은 아래에서 위로, 원정팀은 위에서 아래로
	actions = _fix_direction_of_play(actions, home_team_id)

	# clearance 끝 위치 수정: 끝 위치가 기록된 데이터셋은 pass, shot, carry뿐이므로 별도로 clearance 끝 위치도 보간함
	actions = _fix_clearances(actions)
	actions = _fix_locations(actions)
 
	actions = actions.reset_index(drop=True)
	actions['action_id'] = range(len(actions))
	
	# Verify that there are no missing values in start_x, start_y, end_x, and end_y columns.
	assert actions[["start_x", "start_y", "end_x", "end_y"]].notna().all().all(), f"Missing values in start_x, start_y, end_x, or end_y columns after location fixing. Please check Game ID {actions.game_id.iloc[0]} for more details."

	return cast(DataFrame[VERSASchema], actions)

Location = tuple[float, float]

def _fix_locations(actions, diff_index_threshold = 5):
	for _, period_actions in actions.groupby("period_id"):
		for idx, row in period_actions.iterrows():                 
			if row.type_name in ["Pass_Freekick", "Shot_Freekick", "Pass_Corner", "Shot_Corner", "Penalty Kick", "Throw-In", "Goal Kick"]:
				# 예외 경우: 대부분의 Set Pieces는 Pass or Shot과 동시에 eventype이이 기록되기 때문에 _fix_shot_end_location에서 정의가 가능하다.
				# 그러니 일부 이벤트는 Pass or Shot을 동시에 록하지 않아서 끝 위치가 존재함에도 대체되지가 않는 경우가 존재한다.
				# 또한 Tackle, Duel과 같이 전혀 연관없는 이벤트에도 끝 위치를 기록하는 경우가 존재하므로 이벤트 타입에 따라 끝 위치를 다르게 정의한다
				if pd.isna(row.end_x) or pd.isna(row.end_y):
					if idx < len(period_actions)-1:
						next_period_actions = period_actions[
							(period_actions.index > idx) &
							(period_actions.index < idx + diff_index_threshold) &
							(period_actions[["start_x", "start_y"]].notna().all(axis=1))
						]
						period_actions.at[idx, "end_x"] = next_period_actions.iloc[0].start_x if not next_period_actions.empty else row.start_x
						period_actions.at[idx, "end_y"] = next_period_actions.iloc[0].start_y if not next_period_actions.empty else row.start_y
					else:
						period_actions.at[idx, "end_x"] = row.start_x
						period_actions.at[idx, "end_y"] = row.start_y
			elif row.type_name in ["Catch", "Parry"]:
				if pd.isna(row.start_x) or pd.isna(row.start_y):
					if idx > 0:
						period_actions.at[idx, "start_x"] = period_actions.at[idx-1, "end_x"]
						period_actions.at[idx, "start_y"] = period_actions.at[idx-1, "end_y"]
					elif idx < len(period_actions) - 1:
						next_period_actions = period_actions[
							(period_actions.index > idx) &
							(period_actions.index < idx + diff_index_threshold) &
							(period_actions[["start_x", "start_y"]].notna().all(axis=1))
						]
						period_actions.at[idx, "start_x"] = next_period_actions.iloc[0].start_x if not next_period_actions.empty else row.start_x
						period_actions.at[idx, "start_y"] = next_period_actions.iloc[0].start_y if not next_period_actions.empty else row.start_y
					else:
						raise ValueError("Missing start location for Catch or Parry event, and no adjacent events to infer from.")
      
				period_actions.at[idx, "end_x"] = period_actions.at[idx, "start_x"]
				period_actions.at[idx, "end_y"] = period_actions.at[idx, "start_y"]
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
						next_period_actions = period_actions[
							(period_actions.index > idx) &
							(period_actions.index < idx + diff_index_threshold) &
							(period_actions[["start_x", "start_y"]].notna().all(axis=1))
						]
						period_actions.at[idx, "end_x"] = next_period_actions.iloc[0].start_x if not next_period_actions.empty else row.start_x
						period_actions.at[idx, "end_y"] = next_period_actions.iloc[0].start_y if not next_period_actions.empty else row.start_y
					else:
						period_actions.at[idx, "end_x"] = row.start_x
						period_actions.at[idx, "end_y"] = row.start_y
			else:
				raise ValueError(f"Unexpected value: {row.type_name}")
			
		actions.update(period_actions)
	return actions

def _drop_foul_won(df_actions: pd.DataFrame) -> pd.DataFrame:
	"""
	Foul Won 이벤트 제거
	"""
	foul_won = df_actions[df_actions['type_name'] == 'Foul Won']
	if not foul_won.empty:
		print(f"\nDropping Foul Won actions: {foul_won[PRINT_COLS]}")

	return df_actions[df_actions["type_name"] != "Foul Won"].reset_index(drop=True)

# relative 정보 설정
def _get_relative_info(row, events):
	relative_event_id, relative_time_seconds = np.nan, np.nan
	relative_team_id, relative_player_id = np.nan, np.nan
	
	if row.type == "Pass":
		related_event = events[
			(events["event_id"].isin(row.related_events)) & # include related events. 
			(events["type"] == "Ball Receipt*") & # related event must be Ball Receipt*
			(events["player_id"] == row.get("extra", {}).get("pass", {}).get("recipient", {}).get("id", None)) # related event player_id must match pass recipient id
		]
	# elif row.type in ["Duel", "50/50"]: # TODO: remove duel in versa.
		# related_event = events[
		# 	(events["event_id"].isin(row.related_events)) &
		# 	(events["type"] == row.type)
		# ]
	elif row.type in ["Foul Committed", "Foul Won"]: # Foul Committed - Foul Won pair
		related_event = events[
			(events["event_id"].isin(row.related_events)) &
			(events["type"].isin(["Foul Committed", "Foul Won"]))
		]
	else:
		related_event = pd.DataFrame()
		pass

	if not related_event.empty:
		relative_event_id, relative_team_id, relative_player_id = related_event[["event_id", "team_id", "player_id"]].values[0]
		relative_time_seconds = pd.to_timedelta(related_event.timestamp).dt.total_seconds().values[0]

	return relative_event_id, relative_time_seconds, relative_team_id, relative_player_id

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
	df_events = df_events[~df_events["type"].isin(remove_event_types)]
	return df_events.reset_index(drop=True)

def _insert_interception_passes(df_events: pd.DataFrame) -> pd.DataFrame:
	"""Insert interception actions before passes.

	This function converts passes that are also interceptions (type 64) in the
	StatsBomb event data into two separate events, first an interception and
	then a pass.

	Parameters
	----------
	df_events : pd.DataFrame
		StatsBomb event dataframe

	Returns
	-------
	pd.DataFrame
		StatsBomb event dataframe in which passes that were also denoted as
		interceptions in the StatsBomb notation are transformed into two events.
	"""

	def is_interception_pass(x: dict) -> bool:  # type: ignore
		# 경기가 중단되는 패스(Injury Clearance)의 경우 제외
		return (
			(x.get("extra", {}).get("pass", {}).get("type", {}).get("name", None) == "Interception") and
			(x.get("extra", {}).get("pass", {}).get("outcome", {}).get("name", None) not in ["Injury Clearance"])
		)

	df_events_interceptions = df_events[df_events.apply(is_interception_pass, axis=1)].copy()

	if not df_events_interceptions.empty:
		df_events_interceptions["type"] = "Interception"
		df_events_interceptions["extra"] = [
			{"interception": {"outcome": {"id": 16, "name": "Success In Play"}}}
		] * len(df_events_interceptions)

		df_events = pd.concat([df_events_interceptions, df_events], ignore_index=True)
		df_events = df_events.sort_values(["period_id", "timestamp", "index"], kind="mergesort")
		df_events = df_events.reset_index(drop=True)

	return df_events

def _insert_recovery_passes(df_events: pd.DataFrame) -> pd.DataFrame:
	"""Insert recovery actions before passes.

	This function converts passes that are also recoverys (type 64) in the
	StatsBomb event data into two separate events, first an recovery and
	then a pass.

	Parameters
	----------
	df_events : pd.DataFrame
		StatsBomb event dataframe

	Returns
	-------
	pd.DataFrame
		StatsBomb event dataframe in which passes that were also denoted as
		recoverys in the StatsBomb notation are transformed into two events.
	"""

	def is_recovery_pass(x: dict) -> bool:  
		# 경기가 중단되는 패스(Injury Clearance)의 경우 인터셉션 제외
		return (
			(x.get("extra", {}).get("pass", {}).get("type", {}).get("name", None) == "Recovery") and
			(x.get("extra", {}).get("pass", {}).get("outcome", {}).get("name", None) not in ["Injury Clearance"])
		)

	df_events_recovery = df_events[df_events.apply(is_recovery_pass, axis=1)].copy()

	# Recovery 패스인 경우, Recovery 삽입(Recovery -> Pass)
	if not df_events_recovery.empty:
		df_events_recovery["type"] = "Ball Recovery"
		df_events_recovery["extra"] = [
			{"ball_recovery": {"recovery_failure": False}} # recovery_failure가 False인 경우, 성공적인 볼 회수
		] * len(df_events_recovery)

		df_events = pd.concat([df_events_recovery, df_events], ignore_index=True)
		df_events = df_events.sort_values(["period_id", "timestamp", "index"], kind="mergesort")
		df_events = df_events.reset_index(drop=True)

	return df_events

def _insert_tackle_duels(df_events: pd.DataFrame) -> pd.DataFrame:
	"""Insert tackle actions after duels.

	This function converts duels that are also tackles (type 1) in the
	StatsBomb event data into two separate events, first a duel and
	then a tackle.

	Parameters
	----------
	df_events : pd.DataFrame
		StatsBomb event dataframe

	Returns
	-------
	pd.DataFrame
		StatsBomb event dataframe in which duels that were also denoted as
		tackles in the StatsBomb notation are transformed into two events.
	"""

	on_ball_like = ["Pass", "Ball Receipt*", "Carry", "Ball Recovery", 
				 "Miscontrol", "Clearance", "Dribble", 
				 "Shot", "Interception", "Error"
				]
	def is_duel_with_tackle(x: dict) -> bool:  # type: ignore
		return x.get("extra", {}).get("duel", {}).get("type", {}).get("name", None) == "Tackle"

	df_events_tackle_with_duels = df_events[df_events.apply(is_duel_with_tackle, axis=1)].copy()

	# Duel이면서 Tackle인 경우, Duel 이후 Tackle 삽입
	for idx, row in df_events_tackle_with_duels.iterrows():
		# Tackle의 결과 재정의
		# VERSA(+BEPRO)는 loose ball를 만드는 Tackle도 성공으로 간주하지만, StatsBomb은 loose ball 이후에 상대팀이 공을 잡으면 Lost In Play로 간주
		# Lost In Play 중 subsequent 액션이 Ball Recovery인 경우, 성공으로 간주
		outcome = row.extra.get("duel", {}).get("outcome", {}).get("name", None)
		if outcome in ['Lost In Play']:
			prev_on_ball = df_events[(df_events.index < idx) & (df_events["type"].isin(on_ball_like))].iloc[-1]
			next_on_ball = df_events[(df_events.index > idx) & (df_events["type"].isin(on_ball_like))].iloc[0]

			# 태클 이후 이전 on_ball을 가진 선수가 공을 다시 잡은 경우, 실패한 태클로 간주
			if prev_on_ball.player_id != next_on_ball.player_id:
				df_events_tackle_with_duels.at[idx, "extra"] = {
					"duel": {
						"type": {"id": 11, "name": "Tackle"},
						"outcome": {"id": np.nan, "name": "Created Loose Ball"}
					}
				}
				
	if not df_events_tackle_with_duels.empty:
		df_events_tackle_with_duels["type"] = "Tackle"
		df_events_tackle_with_duels["duration"] = 0

		df_events = pd.concat([df_events, df_events_tackle_with_duels], ignore_index=True)
		df_events = df_events.sort_values(["period_id", "timestamp", "index"], kind="mergesort")
		df_events = df_events.reset_index(drop=True)

	return df_events

def _insert_duels(df_events: pd.DataFrame) -> pd.DataFrame:
	"""Insert paired duel actions.

	This function ensures that duels (type 1) in the StatsBomb event data are
	represented as paired events, one for each player involved in the duel.

	Parameters
	----------
	df_events : pd.DataFrame
		StatsBomb event dataframe

	Returns
	-------
	pd.DataFrame
		StatsBomb event dataframe in which duels are represented as paired events.
	"""

	df_events_duels = df_events[df_events.type == "Duel"].copy()

	# Duel인 경우, reactor의 Duel도 삽입
	# BEPRO에서는 Duel 쌍이 모두 존재하지만, StatsBomb에서는 단일 Duel만 존재하고 다른 선수는 relaeted_events로만 표현
	new_duel_rows = []
	for _, duel_row in df_events_duels.iterrows():
		# type이 Aerial Lost인 경우, outcome이 None
		outcome = duel_row.extra.get("duel", {}).get("outcome", {}).get("name", "Aerial Lost")

		new_duel = df_events[df_events["event_id"].isin(duel_row.related_events)]
		if new_duel.empty:
			print(f"Related event not found for duel with event_id {duel_row.event_id}")
			print(df_events.loc[duel_row.name, ["game_id", "period_id", "team_id", "player_id", "type", "index", "related_events", "extra"]])
			continue
		
		new_duel = new_duel.iloc[0].copy()
		new_duel["type"] = "Duel"
		new_duel["related_events"] = [duel_row.event_id]
		new_duel["duration"] = 0
		new_duel["extra"] = {
			"duel": {
				"type": {},
				# outcome: 기존 Duel 이벤트의 outcome과 반대되는 outcome 설정
				"outcome": {"name": "Lost In Play" if outcome in ["Success In Play", "Success Out", "Success", "Won"] else "Success In Play"}
			}
		}
		new_duel_rows.append(new_duel)

	if new_duel_rows:
		df_events = pd.concat([pd.DataFrame(new_duel_rows), df_events], ignore_index=True)
		df_events = df_events.sort_values(["period_id", "timestamp", "index"], kind="mergesort")
		df_events = df_events.reset_index(drop=True)

	return df_events

def _insert_goal_conceded(df_events: pd.DataFrame) -> pd.DataFrame:
	"""
	Own Goal Against: 자책골의 원인 제공자 -> versa에서 Own Goal과 동일한 이벤트
	Own Goal For: 자책골로 인해 득점이 인정된 팀. Own Goal Against 이벤트와 쌍으로 존재하기 위함일 뿐 의미없는 이벤트임.

	자책골로 인한 Goal Conceded 이벤트는 존재하지 않기 때문에 Own Goal Against 이벤트를 기반으로 Goal Conceded 이벤트로 생성
	"""

	df_own_goal_against = df_events[df_events["type"] == "Own Goal Against"].copy()

	new_goal_conceded_rows = []
	for _, keeper_row in df_own_goal_against.iterrows():
		# find goalkeeper because event data does not contain Goal Conceded event by Own Goal Against
		keeper_events = df_events[
			(df_events["position_name"] == "Goalkeeper") &
			(df_events["team_id"] == keeper_row.team_id)
		]
		nearest_keeper = keeper_events.iloc[(keeper_events["index"] - keeper_row["index"]).abs().argsort()[:1]]

		# 이벤트 변환
		new_goal_conceded = {
			"game_id": keeper_row.game_id,
			"event_id": f"{keeper_row.event_id}_goal_conceded", # 기존 event_id에 suffix를 붙여서 새로운 event_id 생성
			"period_id": keeper_row.period_id,
			"timestamp": keeper_row.timestamp,
			"second": keeper_row.second,
			"index": keeper_row["index"], # keeper_row.index로 하면, Index 객체가 반환됨
			"team_id": nearest_keeper.team_id.values[0],		 # 자책골을 허용한 팀의 골키퍼
			"team_name": nearest_keeper.team_name.values[0], 	 # 자책골을 허용한 팀의 골키퍼
			"player_id": nearest_keeper.player_id.values[0],	 # 자책골을 허용한 팀의 골키퍼
			"player_name": nearest_keeper.player_name.values[0], # 자책골을 허용한 팀의 골키퍼
			"position_name": "Goalkeeper",
			"type": "Goal Keeper",
			"extra": {
				"goalkeeper": {"type": {"id": 26, "name": "Goal Conceded"}}
			}
		}
		new_goal_conceded_rows.append(new_goal_conceded)

	if new_goal_conceded_rows:
		df_events = pd.concat([df_events, pd.DataFrame(new_goal_conceded_rows)], ignore_index=True)
		df_events = df_events.sort_values(["period_id", "timestamp", "index"], kind="mergesort")
		df_events = df_events.reset_index(drop=True)

	return df_events.reset_index(drop=True)

def _insert_offside(df_events: pd.DataFrame) -> pd.DataFrame:
	"""
	Pass -> Offside의 경우, 별도의 Offside 이벤트로 기록하지 않고, Pass 이벤트의 outcome으로 기록하므로 Offside 이벤트를 추가함
	"""
	df_events_offside_pass = df_events[df_events["extra"].apply(
		lambda x: x.get("pass", {}).get("outcome", {}).get("name") == "Pass Offside")
	].copy()

	if not df_events_offside_pass.empty:
		df_events_offside_pass["type"] = "Foul Committed" # "Offside"
		df_events_offside_pass["extra"] = [{"foul_committed": {"card": {"name": "Offside"}}} for _ in range(len(df_events_offside_pass))] # [{} for _ in range(len(df_events_offside_pass))]
		df_events_offside_pass["related_events"] = [[] for _ in range(len(df_events_offside_pass))]

		df_events = pd.concat([df_events, df_events_offside_pass], ignore_index=True)
		df_events = df_events.sort_values(["period_id", "timestamp", "index"], kind="mergesort")
		df_events = df_events.reset_index(drop=True)

	return df_events

def _convert_pause(df_events: pd.DataFrame, diff_index_threshold = 5) -> pd.DataFrame:
	"""
		Referee Ball-Drop: 심판이 공을 떨어뜨려 경기를 재개하는 경우
  		Injury Stoppage: 부상으로 인한 경기 중단의 경우, Pause 이벤트로 기록

		두 이벤트는 동시에 발생할 수도 있으며, 독립적으로 발생할 수도 있음
		i) Injury Stoppage + Referee Ball-Drop: 부상으로 인한 경기 중단이 발생하고, 심판이 공을 떨어뜨려 경기를 재개하는 경우
		ii) Injurt Stoppage + (camera on): 부상으로 인한 경기 중단이 발생하지만, 심판이 공을 떨어뜨려 경기를 재개하지 않는 이벤트는 생략된 경우 (카메라에 잡히지 않음)
		iii) Referee Ball-Drop: 부상 외 경기가 중단되는 상황 (관중 난입 등)
  
		3가지 모두 PAUSE로 변환되지만, i)의 경우에는 1회 Pause 이벤트만 변환되도록 함
  
	"""
	
	def is_pause(x: dict) -> bool:  
		return x.get("type") in ["Injury Stoppage", "Referee Ball-Drop"]

	df_events_pause = df_events[df_events.apply(is_pause, axis=1)].copy()

	if not df_events_pause.empty:
		is_first_pause = df_events_pause.index.to_series().diff().fillna(diff_index_threshold + 1) > diff_index_threshold # 연속된 Pause 이벤트 중 첫 번째 이벤트만 변환
		df_events_pause = df_events_pause[is_first_pause]
		df_events_pause["type"] = "Pause"

		for idx, pause_row in df_events_pause.iterrows():
			if isinstance(pause_row.location, list) and len(pause_row.location) in [2, 3]: # 위치 정보가 이미 존재하는 경우,
				continue
			
			prev_events = df_events[
				(df_events["period_id"] == pause_row["period_id"]) &
				(df_events["index"] < pause_row["index"]) &
				(df_events["index"] - pause_row["index"] >= -diff_index_threshold) & # Pause 이벤트 이전 일정 인덱스 범위 내의 이벤트만 고려
				(pd.notna(df_events["location"])) &
				(df_events["location"].apply(lambda loc: isinstance(loc, list) and len(loc) in [2, 3])) # 위치 정보가 유효한 이벤트만 고려
			]
			next_events = df_events[
				(df_events["period_id"] == pause_row["period_id"]) &
				(df_events["index"] > pause_row["index"]) &
				(df_events["index"] - pause_row["index"] <= diff_index_threshold) & # Pause 이벤트 이후 일정 인덱스 범위 내의 이벤트만 고려
				(pd.notna(df_events["location"])) &
				(df_events["location"].apply(lambda loc: isinstance(loc, list) and len(loc) in [2, 3])) # 위치 정보가 유효한 이벤트만 고려
			]
			if next_events.empty:
				if prev_events.empty:
					raise ValueError(f"유효한 위치 정보를 가진 이벤트가 없습니다: {pause_row}")
				df_events_pause.at[idx, "location"] = prev_events["location"].values[-1]
			else:
				df_events_pause.at[idx, "location"] = next_events["location"].values[0]

		df_events = pd.concat([df_events, df_events_pause], ignore_index=True)
		df_events = df_events.sort_values(["period_id", "timestamp", "index"], kind="mergesort")
		df_events = df_events.reset_index(drop=True)
  
	return df_events
		
	
def _add_goalkeeper_height(df_events: pd.DataFrame) -> pd.DataFrame:
    
	"""Insert paired duel actions.

	This function ensures that duels (type 1) in the StatsBomb event data are
	represented as paired events, one for each player involved in the duel.

	Parameters
	----------
	df_events : pd.DataFrame
		StatsBomb event dataframe

	Returns
	-------
	pd.DataFrame
		StatsBomb event dataframe in which duels are represented as paired events.
	"""

	df_events_goalkeeper = df_events[df_events.type == "Goal Keeper"].copy()

	# Duel인 경우, Duel 쌍으로 삽입
	if not df_events_goalkeeper.empty:
		for idx, keeper_row in df_events_goalkeeper.iterrows():
			prev_events = df_events[
				(df_events["period_id"] == keeper_row["period_id"]) &
				(df_events["index"] < keeper_row["index"]) # timestampe가 동일한 경우가 있으므로 index 기준으로 이전 이벤트를 찾음
			]

			if prev_events.empty:
				print(f"self-loop이 아닌 이전 이벤트가 없습니다: {keeper_row}")
				continue
			
			df_events.at[idx, "extra"] = {
				"goalkeeper": {
					"type": {
						"id": keeper_row.extra.get("goalkeeper", {}).get("type", {}).get("id", None), 
						"name": keeper_row.extra.get("goalkeeper", {}).get("type", {}).get("name", None),
						"height": prev_events.iloc[-1].extra.get("pass", {}).get("height", {}).get("name", None)
					},
					"outcome": {
						"id": keeper_row.extra.get("goalkeeper", {}).get("outcome", {}).get("id", None), 
						"name": keeper_row.extra.get("goalkeeper", {}).get("outcome", {}).get("name", None)
					},
				}
			}
	
	return df_events

def _add_unknown_pass_outcome(df_events: pd.DataFrame, margin_time_seconds: int = 10) -> pd.DataFrame:
	"""Set the outcome of 'unKnown' passes to 'Successful'.

	In StatsBomb data, some passes have an outcome of 'unKnown', which can
	make it difficult to determine whether the pass was successful or not.
	This function sets the outcome of these 'unKnown' passes to 'Successful',
	based on the assumption that most passes are successful.

	Parameters
	----------
	df_events : pd.DataFrame
		StatsBomb event dataframe

	Returns
	-------
	pd.DataFrame
		StatsBomb event dataframe with updated pass outcomes.
	"""

	def is_unknown_pass(x: dict) -> bool:  # type: ignore
		return x.get("extra", {}).get("pass", {}).get("outcome", {}).get("name") == "Unknown"
	
	df_events_unknown_pass = df_events[df_events.apply(is_unknown_pass, axis=1)].copy()	

	if not df_events_unknown_pass.empty:	
		for idx, pass_row in df_events_unknown_pass.iterrows():
			# next_foul_events: 'unKnown' 패스 이후에 발생한 상대팀의 파울 이벤트가 존재하는 경우에만 Successful로 간주
			next_foul_events = df_events[
				(df_events["period_id"] == pass_row["period_id"]) &
				(df_events["index"] > pass_row["index"]) & # timestampe가 동일한 경우가 있으므로 index 기준으로 이후 이벤트를 찾음
				(df_events["second"] - pass_row["second"] <= margin_time_seconds) & # 패스 이후 10초 이내 이벤트만 고려
				(df_events["team_id"] != pass_row["team_id"]) & # 상대팀 이벤트만 고려
				(df_events.type == "Foul Committed")
			]

			df_events.at[idx, "extra"] = {
				"pass": {
					**pass_row.extra.get("pass", {}),
					"outcome": {"id": 72, "name": "Unknown", "names": "Stopped" if next_foul_events.empty else "Fouls Drawn"} # 'unKnown' -> 'Successful'로 변경
				}
			}

	return df_events

def _drop_advantage(df_events: pd.DataFrame) -> pd.DataFrame:
	"""
	Drop events with foul advantage.
		i) If a "Foul Won" event appears immediately after an advantage "Foul Committed", remove both events. 사이에 진행된 이벤트는 전이가 계속 진행된 것으로 간주
		ii) If a "Foul Committed" event appears immediately after an advantage "Foul Won", remove both events. 사이에 진행된 이벤트는 전이가 계속 진행된 것으로 간주
		ex) Carry -> Foul Committed(advantage=True) -> Pass -> Foul Won(advantage=True) -> receive인 경우, Carry -> Pass -> receive로 변환

	예외 사항: Adavantage가 Foul Committed / Foul Won 중 하나에만 적용된 경우, 두 이벤트 모두 제거하지 않음.
	- Foul Committed 이벤트에서는 referee가 advantage를 선언했지만, Foul Won 이벤트에서는 advantage가 선언되지 않고 파울을 인정한 경우
	"""

	def is_foul_committed_advantage(x: dict) -> bool:  # type: ignore
		return (
			(x.get("extra", {}).get("foul_committed", {}).get("advantage") == True) and 
			(x.type == "Foul Committed")
		)

	# Foul Committed에서 foul_committed_advantage가 True인 이벤트 찾기
	df_events_foul_committed = df_events[df_events.apply(is_foul_committed_advantage, axis=1)].copy()

	drop_idx = []
	for _, foul_committed_row in df_events_foul_committed.iterrows():
		foul_won = df_events[
			(df_events["period_id"] == foul_committed_row["period_id"]) &
			(df_events["event_id"].isin(foul_committed_row.related_events)) &
			(df_events.type == "Foul Won")
			#(df_events["extra"].apply(lambda x: x.get("foul_won", {}).get("advantage", False) == True))
		]
		
		drop_idx.append(foul_committed_row.name)
		if not foul_won.empty: # Foul Won 이벤트가 존재하는 경우에도 제거
			drop_idx.append(foul_won.index[0])

	return df_events.drop(index=drop_idx).reset_index(drop=True)

def _infer_xy_fidelity_versions(events: pd.DataFrame) -> tuple[int, int]:
	"""Find out if x and y are integers disguised as floats."""
	mask_shot = events.type == "Shot"
	mask_other = events.type != "Shot"
	locations = events.location.apply(pd.Series)
	mask_valid_location = locations.notna().any(axis=1)
	high_fidelity_shots = (locations.loc[mask_valid_location & mask_shot] % 1 != 0).any(axis=None)
	high_fidelity_other = (locations.loc[mask_valid_location & mask_other] % 1 != 0).any(axis=None)
	xy_fidelity_version = 2 if high_fidelity_other else 1
	shot_fidelity_version = 2 if high_fidelity_shots else xy_fidelity_version

	return shot_fidelity_version, xy_fidelity_version

def _convert_locations(locations: pd.Series, fidelity_version: int) -> npt.NDArray[np.float32]:
	"""Convert StatsBomb locations to spadl coordinates.
		
	StatsBomb coordinates are cell-based, using a 120x80 grid, so 1,1 is the
	top-left square 'yard' of the field (in landscape), even though 0,0 is the
	true coordinate of the corner flag.

	Some matches have metadata like "xy_fidelity_version" : "2", which means
	the grid has higher granularity. In this case 0.1,0.1 is the top left
	cell.
	"""
	# [1, 120] x [1, 80]
	# +-----+------+
	# | 1,1 | 2, 1 |
	# +-----+------+
	# | 1,2 | 2,2  |
	# +-----+------+
	cell_side = 0.1 if fidelity_version == 2 else 1.0
	cell_relative_center = cell_side / 2
	coordinates = np.empty((len(locations), 2), dtype=float) # default: ()
	for i, loc in enumerate(locations):
		if isinstance(loc, list) and len(loc) == 2:
			coordinates[i, 0] = (loc[0] - cell_relative_center) / 120 * versaconfig.field_length
			coordinates[i, 1] = (
				versaconfig.field_width
				- (loc[1] - cell_relative_center) / 80 * versaconfig.field_width
			)
		elif isinstance(loc, list) and len(loc) == 3:
			# A coordinate in the goal frame, only used for the end location of
			# Shot events. The y-coordinates and z-coordinates are always detailed
			# to a tenth of a yard.
			coordinates[i, 0] = (loc[0] - cell_relative_center) / 120 * versaconfig.field_length
			coordinates[i, 1] = (
				versaconfig.field_width - (loc[1] - 0.05) / 80 * versaconfig.field_width
			)
		else:
			# TODO: log warning if location is not in expected format
			# location에 값이 존재하지 않으면 np.empty는 초기화되지 않은 값을 반환하므로, 기존 메모리에 존재하는 이상한 값이 할당되버림
			coordinates[i, 0] = np.nan
			coordinates[i, 1] = np.nan
	coordinates[:, 0] = np.clip(coordinates[:, 0], 0, versaconfig.field_length)
	coordinates[:, 1] = np.clip(coordinates[:, 1], 0, versaconfig.field_width)
	return coordinates


def _get_end_location(row: pd.Series) -> list[float]:	
	if row.type == "Pass":
		return row.get("extra", {}).get("pass", {}).get("end_location", [np.nan, np.nan])
	elif row.type == "Shot":
		return row.get("extra", {}).get("shot", {}).get("end_location", [np.nan, np.nan])
	elif row.type == "Carry":
		return row.get("extra", {}).get("carry", {}).get("end_location", [np.nan, np.nan])
	else:
		return row.location

def _parse_event(row: pd.Series) -> tuple[int, str, str]:
	t = row["type"]

	# 각 이벤트 유형에 대한 파서 함수 매핑
	events_mapping = {
		"Pass": _parse_pass_event,
		"Dribble": _parse_dribble_event,
		"Carry": _parse_carry_event,
		"Foul Committed": _parse_foul_committed_event,
		"Foul Won": _parse_foul_won_event,
		"Duel": _parse_duel_event,
		"Tackle": _parse_tackle_event,
		"Interception": _parse_interception_event,
		"Shot": _parse_shot_event,
		"Own Goal Against": _parse_own_goal_event,
		"Goal Keeper": _parse_goalkeeper_event,
		"Clearance": _parse_clearance_event,
		"Miscontrol": _parse_miscontrol_event, # convert miscontrol to Error in versa.
		"Block": _parse_block_event,
		#"Offside": _parse_offiside_event, # replace offside event with foul committed with offside card
		"Ball Receipt*": _parse_ball_receipt_event,
		"Ball Recovery": _parse_ball_recovery_event,
		#"Dribbled Past": _parse_dribble_past_event, # remove dribble past in versa.
		# "Injury Stoppage": _parse_pause_event,
		# "Referee Ball-Drop": _parse_pause_event,
		"Pause": _parse_pause_event,
		#"50/50": _parse_50_50_duel_event, # remove 50/50 duel in versa.
		#"Shield": _parse_shield_event, # remove shield in versa.
		"Bad Behaviour": _parse_bad_behaviour_event,
		#"Pressure": _parse_pressure_event, # remove pressure in versa.
		#"Dispossessed": _parse_dispossessed_event, # remove dispossessed in versa.
	}

	# 해당 이벤트 유형에 맞는 파서 함수 호출
	parser = events_mapping.get(t, _parse_event_as_non_action)
	a, r, b = parser(row)

	return a, r # return a, r, b
	
def _parse_event_as_non_action(row: pd.Series) -> tuple[str, str, str]:
	a = "Delete"
	r = None
	b = "foot"
	return a, r, b

def _parse_pass_event(row: pd.Series) -> tuple[str, str, str]:
	pass_type = row.extra.get("pass", {}).get("type", {}).get("name", None)
	cross_type = row.extra.get("pass", {}).get("cross", False)
	outcome = row.extra.get("pass", {}).get("outcome", {}).get("name", None)
	body_part = row.extra.get("pass", {}).get("body_part", {}).get("name", None)

	# 패스 유형
	if cross_type:
		a = "Cross"
	elif pass_type == "Free Kick":
		a = "Pass_Freekick"
	elif pass_type == "Corner":
		a = "Pass_Corner"
	elif pass_type == "Goal Kick":
		a = "Goal Kick"
	elif pass_type == "Throw-in":
		a = "Throw-In"
	elif pass_type in ["Interception", "Recovery", "Kick Off"]:
		a = "Pass"
	else:
		a = "Pass" # 특별한 유형이 아닌 일반 패스

	# 패스 결과
	if outcome in ["Incomplete", "Out"]:
		r = "Unsuccessful"
	elif outcome == "Pass Offside":
		r = "Offside"
	elif outcome in ["Injury Clearance", "Stopped"]: # 경기를 중단시키는 패스이므로 삭제 처리
		a = "Delete"
		r = None
	elif outcome in ["Fouls Drawn"]:
		r = "Successful"
	else:
		r = "Successful" # outcome을 기록하지 않은 경우, Successful로 간주

	# 신체 부위
	if body_part == "Head":
		b = "head"
	elif body_part == "Left Foot":
		b = "foot_left"
	elif body_part == "Right Foot":
		b = "foot_right"
	elif body_part == "Drop Kick":
		b = "foot"
	else:
		b = "other"

	return a, r, b

def _parse_dribble_event(row: pd.Series) -> tuple[str, str, str]:
	a = "Take-On"

	outcome = row.extra.get("dribble", {}).get("outcome", {}).get("name", None)
	if outcome == "Incomplete":
		r = "Unsuccessful"
	elif outcome == "Complete":
		r = "Successful"
	else:
		raise ValueError(f"Unknown dribble outcome: {outcome}")
	
	b = "foot"

	return a, r, b

def _parse_carry_event(row: pd.Series) -> tuple[str, str, str]:
	a = "Carry"
	r = "Successful"
	b = "foot"
	return a, r, b

def _parse_foul_committed_event(row: pd.Series) -> tuple[str, str, str]:
	a = "Foul"

	outcome = row.extra.get("foul_committed", {}).get("card", {}).get("name", None)
	if outcome == "Yellow Card":
		r = "Yellow_Card"
	elif outcome == "Second Yellow":
		r = "Second_Yellow_Card"
	elif outcome == "Red Card":
		r = "Direct_Red_Card"
	elif outcome == "Offside":
		r = "Offside"
	else:
		r = "Unsuccessful" # 경고나 퇴장이 없는 경우, fail로 간주

	b = "foot"

	return a, r, b

def _parse_foul_won_event(row: pd.Series) -> tuple[str, str, str]:
	a = "Foul Won"
	r = "Successful" 
	b = "foot"
	return a, r, b

def _parse_duel_event(row: pd.Series) -> tuple[str, str, str]:
	a = "Delete" # "Duel" # TODO: remove duel in versa.
	
	duel_type = row.extra.get("duel", {}).get("type", {}).get("name", None)
	outcome = row.extra.get("duel", {}).get("outcome", {}).get("name", None)
	if outcome in ["Success In Play", "Success Out", "Success", "Won"]:
		r = "Successful"
	elif outcome in ["Lost In Play", "Lost Out"]:
		r = "Unsuccessful"
	elif outcome is None:
		if duel_type == "Aerial Lost":
			# type이 Aerial Lost인 경우, outcome이 None이므로 Unsuccessful로 간주
			r = "Unsuccessful" 
		else:
			raise ValueError(f"Duel outcome is None for duel type: {duel_type}")
	else:
		raise ValueError(f"Unknown duel outcome: {duel_type}, {outcome}")
	
	b = "foot"
	return a, r, b

def _parse_tackle_event(row: pd.Series) -> tuple[str, str, str]:
	a = "Tackle"

	outcome = row.extra.get("duel", {}).get("outcome", {}).get("name", None)
	if outcome in ["Success In Play", "Success Out", "Won", "Created Loose Ball", 'Lost Out']:
		# spadl과 차이점: 'Lost Out'이 Successful로 간주.
		# Lost Out 또한 loose ball를 만들고 그 결과가 Out이므로, Successful로 간주
		r = "Successful"
	elif outcome in ['Lost In Play']: # loose ball을 만든 경우
		r = "Unsuccessful"
	else:
		raise ValueError(f"Unknown tackle outcome: {outcome}")
	b = "foot"
	return a, r, b

def _parse_interception_event(row: pd.Series) -> tuple[str, str, str]:
	outcome = row.extra.get("interception", {}).get("outcome", {}).get("name", None)
	if outcome in ["Lost In Play", "Lost Out", "Lost"]:
		a = "Delete" # Unsuccessful인 경우, 삭제: VERSA에서 공을 빼앗지 못한 Interception은 사용하지 않음
		r = "Unsuccessful"
	elif outcome in ["Success", "Won"]:
		a = "Interception"
		r = "Successful"
	elif outcome in ["Success In Play", "Success Out"]:
		a = "Intervention" # Interception을 수행한 선수가 공을 소유하지 못한 경우, Intervention으로 간주
		r = "Successful"
	else:
		raise ValueError(f"Unknown interception outcome: {outcome}")
	
	b = "foot"
	return a, r, b

def _parse_shot_event(row: pd.Series) -> tuple[str, str, str]:
	shot_type = row.extra.get("shot", {}).get("type", {}).get("name", None)
	if shot_type == "Free Kick":
		a = "Shot_Freekick"
	elif shot_type == "Penalty":
		a = "Penalty Kick"
	elif shot_type == "Corner":
		a = "Shot_Corner"
	elif shot_type == "Open Play":
		a = "Shot"
	elif shot_type == "Kick Off":
		a = "Shot" # 킥오프 시 바로 슛을 시도하는 경우가 있으므로 Shot으로 간주
	else:
		raise ValueError(f"Unknown shot type: {shot_type}")
	
	outcome = row.extra.get("shot", {}).get("outcome", {}).get("name", None)
	if  outcome == "Goal":
		r = "Goal"
	elif outcome in ["Wayward"]:
		r = "Goal Miss" # "Low Quality Shot" # Goal Miss 추가됨 # TODO: rename Goal Miss to Off Target in versa
	elif outcome in ["Post", "Saved to Post"]:
		r = "Goal Miss" #"Off Target" # Goal Post 추가됨  # TODO: rename Goal Miss to Off Target in versa
	elif outcome == "Blocked":
		r = "Blocked"
	elif outcome in ["Saved", "Saved Off Target", "Off T"]:  # TODO: rename Off T to Unsuccessful in versa
		r = "Unsuccessful"
	else:
		raise ValueError(f"Unknown shot outcome: {outcome}")

	# 신체 부위
	body_part = row.extra.get("shot", {}).get("body_part", {}).get("name", None)
	if body_part is None:
		b = "foot"
	elif "Head" in body_part:
		b = "head"
	elif body_part == "Left Foot":
		b = "foot_left"
	elif body_part == "Right Foot":
		b = "foot_right"
	else:
		b = "other"

	return a, r, b

def _parse_own_goal_event(row: pd.Series) -> tuple[str, str, str]:
	a = "Own Goal"
	r = "Unsuccessful" 
	b = "foot"
	return a, r, b

def _parse_goalkeeper_event(row: pd.Series) -> tuple[str, str, str]:
	# 골키퍼 이벤트의 유형과 결과를 모두 보고 타입 변환

	goalkeeper_type = row.extra.get("goalkeeper", {}).get("type", {}).get("name", None)
	height = row.extra.get("goalkeeper", {}).get("type", {}).get("height", None)
	outcome = row.extra.get("goalkeeper", {}).get("outcome", {}).get("name", None)
	body_part = row.extra.get("goalkeeper", {}).get("body_part", {}).get("name", None)
	
	if goalkeeper_type in ["Goal Conceded", "Penalty Conceded"]:
		a = "Goal Conceded"
		r = "Unsuccessful"
	elif goalkeeper_type == "Collected":
		if outcome in ["Success", "Collected Twice"]:
			a = "Catch"
			r = "Successful" # Catch is always successful
		elif outcome == "Fail": # TODO: remove Aerial Clearance and Defensive Line Support in versa.
			a = "Delete" #"Aerial Clearance" if height == "High Pass" else "Defensive Line Support"
			r = "Unsuccessful"
		else:
			raise ValueError(f"Unknown goalkeeper outcome in Collected: {outcome}")
	elif goalkeeper_type == "Keeper Sweeper": # TODO: remove Aerial Clearance and Defensive Line Support in versa.
		a = "Delete" #"Defensive Line Support"
		r = "Successful" # Claim의 경우, Defensive Line Support + Recovery 성격을 띄지만, 정확한 공의 소유이후 액션을 구분하기 위해 versa 필요
	elif goalkeeper_type == "Penalty Saved":
		if outcome in ["Success", "Saved Twice"]:
			a = "Catch"
			r = "Successful" # Catch is always successful
		elif outcome in ['In Play Danger', 'In Play Safe', 'Touched Out']:
			a = "Parry"
			r = "Successful" # Parry is always successful
		else:
			raise ValueError(f"Unknown goalkeeper outcome in Penalty Saved: {outcome}")
	elif goalkeeper_type == "Punch":
		if outcome in ["Success", "In Play Danger", "In Play Safe", "Punched out"]:
			a = "Parry"
			r = "Successful" # Parry is always successful
		elif outcome == "Fail": # TODO: remove Aerial Clearance and Defensive Line Support in versa.
			a = "Delete" #"Aerial Clearance" if height == "High Pass" else "Defensive Line Support"
			r = "Unsuccessful"
		else:
			raise ValueError(f"Unknown goalkeeper outcome in Punch: {outcome}")
	elif goalkeeper_type == "Penalty Saved To Post":
		a = "Parry"
		r = "Successful" # Parry is always successful
	elif goalkeeper_type in ["Save", "Saved to Post", "Shot Saved", "Shot Saved Off Target", "Shot Saved to Post"]:
		if outcome in ["Success", "Saved Twice"]:
			a = "Catch"
			r = "Successful" # Catch is always successful
		elif outcome in ["In Play Danger", "In Play Safe", "Touched Out"]:
			a = "Parry"
			r = "Successful" # Parry is always successful
		else:
			raise ValueError(f"Unknown goalkeeper outcome in Save: {outcome}")
	elif goalkeeper_type == "Smother":
		a = "Tackle"
		if outcome in ["Success", "Won", "Success In Play", "Success Out", "Lost Out"]:
			r = "Successful"
		elif outcome in ["Lost", "Lost In Play"]:
			r = "Unsuccessful"
		else:
			raise ValueError(f"Unknown goalkeeper outcome in Smother: {outcome}")
	elif goalkeeper_type == "Shot Faced":
		a = "Delete" # 골키퍼가 stop한 것 뿐이므로, 삭제
		r = None
	else:
		raise ValueError(f"Unknown goalkeeper type: {goalkeeper_type}")

	if body_part is None:
		b = "other"
	elif "Head" in body_part:
		b = "head"
	elif body_part == "Left Foot":
		b = "foot_left"
	elif body_part == "Right Foot":
		b = "foot_right"
	elif "Foot" in body_part or body_part == "Drop Kick":
		b = "foot"
	else:
		b = "other"

	return a, r, b

def _parse_clearance_event(row: pd.Series) -> tuple[str, str, str]:
	a = "Clearance"
	r = "Successful"
	body_part = row.extra.get("clearance", {}).get("body_part", {}).get("name", None)

	if body_part is None:
		b = "foot"
	elif "Head" in body_part:
		b = "head"
	elif body_part == "Left Foot":
		b = "foot_left"
	elif body_part == "Right Foot":
		b = "foot_right"
	elif "Foot" in body_part:
		b = "foot"
	else:
		b = "other"

	return a, r, b

def _parse_miscontrol_event(row: pd.Series) -> tuple[str, str, str]:
	a = "Error"
	r = "Unsuccessful"
	b = "foot"
	return a, r, b

def _parse_block_event(row: pd.Series) -> tuple[str, str, str]:
	deflection_bool = row.extra.get("block", {}).get("deflection", False)
	a = "Block" # "Deflection" if deflection_bool else "Block" # TODO: merge Deflection into Block in versa.
	r = "Successful"
	b = "foot"
	return a, r, b

def _parse_offiside_event(row: pd.Series) -> tuple[str, str, str]:
	a = "Offside"
	r = None
	b = "foot"
	return a, r, b

def _parse_ball_receipt_event(row: pd.Series) -> tuple[str, str, str]:
	outcome = row.extra.get("ball_receipt", {}).get("outcome", {}).get("name", None)
	
	# we don't use unsuccessful receives in versa
	# Statsbomb don't record 'Ball Received' in Bepro format
	a = "Delete" if outcome == "Incomplete" else "Pass Received"
	b = "foot"  # 신체 부위 기본값
	r = "Successful"    # receive is always successful in versa format
	return a, r, b

def _parse_ball_recovery_event(row: pd.Series) -> tuple[str, str, str]:
	# if recovery failed, we treat it as a non-action
	recovery_failure = row.extra.get("ball_recovery", {}).get("recovery_failure", False)

	# a = "Delete" if recovery_failure else "Recovery" # 실패한 볼 회수도 소유권에 영향을 미치므로 DELETE -> Error로 변경
	a = "Error" if recovery_failure else "Recovery" # 실패한 볼 회수도 소유권에 영향을 미치므로 DELETE -> Error로 변경
	r = "Unsuccessful" if recovery_failure else "Successful"
	b = "foot"
	return a, r, b

def _parse_dribble_past_event(row: pd.Series) -> tuple[str, str, str]:
	a = "Dribbled Past"
	r = None
	b = "foot"
	return a, r, b

def _parse_pause_event(row: pd.Series) -> tuple[str, str, str]:
	a = "Pause"
	r = "Successful" 
	b = "other"
	return a, r, b

def _parse_50_50_duel_event(row: pd.Series) -> tuple[str, str, str]:
	a = "Duel"

	outcome = row.extra.get("50_50", {}).get("outcome", {}).get("name", None)
	if outcome in ["Won", "Success To Team", "Success To Opposition"]:
		# Success To Opposition: Duel은 성공했지만, 공은 상대팀이 가져감: bepro에서도 해당 케이스는 Successful로 간주
		r = "Successful"
	elif outcome in ["Lost"]:
		r = "Unsuccessful"
	else:
		raise ValueError(f"Unknown 50/50 duel outcome: {outcome}")
	
	b = "foot"
	return a, r, b

def _parse_shield_event(row: pd.Series) -> tuple[str, str, str]:
	a = "Shield"
	r = None
	b = "foot"
	return a, r, b

def _parse_bad_behaviour_event(row: pd.Series) -> tuple[str, str, str]:
	a = "Foul"

	outcome = row.extra.get("bad_behaviour", {}).get("card", {}).get("name", None)
	if outcome == "Yellow Card":
		r = "Yellow_Card"
	elif outcome == "Second Yellow":
		r = "Second_Yellow_Card"
	elif outcome == "Red Card":
		r = "Direct_Red_Card"
	else:
		r = "Unsuccessful" # 경고나 퇴장이 없는 경우, fail로 간주

	b = "foot"
	return a, r, b

def _parse_pressure_event(row: pd.Series) -> tuple[str, str, str]:
	a = "Pressure"
	r = None
	b = "foot"
	return a, r, b

def _parse_dispossessed_event(row: pd.Series) -> tuple[str, str, str]:
	a = "Delete"
	r = "Unsuccessful"
	b = "foot"
	return a, r, b
