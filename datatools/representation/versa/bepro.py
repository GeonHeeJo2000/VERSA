"""bepro data to VERSA converter."""

from typing import Any, cast, Optional

import numpy as np
import pandas as pd  # type: ignore
from pandera.typing import DataFrame
from scipy.optimize import linear_sum_assignment # Hungarian algorithm
from .schema import VERSASchema
from .utils import get_surrounding_bepro_events
from .base import _fix_clearances, _unify_events
from datatools.representation import spadl
from datatools.representation.spadl.bepro import (
    _clean_events,
    _sort_sequence,
    _fix_direction_of_play,
    _convert_pass_locations,
    _convert_shot_locations
)
import datatools.representation.versa as versa

from .config import GOAL_LINE_LENGTH, SETPIECE_LIKE, PRINT_COLS
from . import config as versaconfig

Eighteen_YARD = 16.4592 # 18yard = 16.4592meter

def convert_to_actions(
    events: pd.DataFrame, 
    sequences: pd.DataFrame, 
    home_team_id: int, 
	xy_fidelity_version: Optional[int] = None,
	shot_fidelity_version: Optional[int] = None,
    df_teams: Optional[pd.DataFrame] = None,
    df_players: Optional[pd.DataFrame] = None
) -> DataFrame[VERSASchema]:
    """
    Convert K-league events to VERSA actions.
    """
   
    events = events.sort_values(
        ["period_id", "event_time"], 
        kind="mergesort"
    ).reset_index(drop=True) 
    # 분석에 활용하지 않은 이벤트 제거: 결측치 & 중복값
    # TODO: remove duel, aerial clearance, defensive line support in versa.
    events = _clean_events(events, remove_event_types=["Substitution", "Control Under Pressure", "Duel", "Aerial Clearance", "Defensive Line Support"])
    events = _sort_sequence(events, sequences) 
    
    events = _convert_exception_events(events) # 예외 이벤트 처리
    events = _convert_pass_locations(events) # 패스의 끝 위치를 추정하여 보간
    events = _convert_shot_locations(events) # 슛의 끝 위치를 추정하여 보간

    # 홈팀과 원정팀의 플레이 방향을 고정 : 홈팀은 아래에서 위쪽으로, 원정팀은 위에서 아래쪽으로 플레이합니다.
    events = _fix_direction_of_play(events, home_team_id) 
    
    # 동일한 특성을 갖는 이벤트는 병합
    events = _get_relative_info(events) 
    events = _convert_versa_events(events) # VERSA 이벤트로 변환하는 작업
    events = _parse_event(events).reset_index(drop=True)

    actions = pd.DataFrame()
    actions["game_id"] = events.game_id.astype(int)
    actions["original_event_id"] = events.event_id.apply(lambda id: str(int(id)) if isinstance(id, (int, float)) else str(id))
    actions["period_id"] = events.period_id.astype(int)

    # convert minute to absolute second
    # event_time(bepro): Time When the event occurred during the match, in the format of milliseconds after the match started
    # First half kick-off: 0(ms), second half kick-off: 2,700,000(ms)
    # Value can be greater than 2,700,000(ms) in the first half bacause of the stoppage time(period로 구분)
    actions["time_seconds"] = (
        events["event_time"] * 0.001 #convert milliseconds to seconds
        - ((events.period_id > 1) * 45 * 60) # convert 45(minutes) to 45*60(seconds)
        - ((events.period_id > 2) * 45 * 60)
        - ((events.period_id > 3) * 15 * 60)
        - ((events.period_id > 4) * 15 * 60)
    )
    actions["relative_time_seconds"] = (
        events["relative_event_time"] * 0.001 #convert milliseconds to seconds
        - ((events.period_id > 1) * 45 * 60) # convert 45(minutes) to 45*60(seconds)
        - ((events.period_id > 2) * 45 * 60)
        - ((events.period_id > 3) * 15 * 60)
        - ((events.period_id > 4) * 15 * 60)
    )

    actions["team_id"] = events.team_id
    actions["player_id"] = events.player_id
    
    actions["relative_event_id"] = events.relative_event_id.apply(lambda id: str(int(id)) if pd.notna(id) and isinstance(id, (int, float)) else str(id) if isinstance(id, str) else np.nan)
    actions["relative_team_id"] = events.relative_player_id.map(events.groupby("player_id")["team_id"].first())
    actions["relative_player_id"] = events.relative_player_id

    # K-league경기장 형태를 SPADL형태로 변환 : 68x105 -> 105x68로 변환
    actions["start_x"] = events.y
    actions["start_y"] = GOAL_LINE_LENGTH - events.x
    actions["end_x"] = events.end_y
    actions["end_y"] = GOAL_LINE_LENGTH - events.end_x

    # 주의 사항: type_name 기반으로 필터링을 진행하기 때문에 가장 마지막에 event정보를 사용해야 함 (먼저 제거하면 events과 actions의 인덱스가 맞지 않음)
    actions["type_name"] = events.event_types.apply(lambda x: x.get("event_type", np.nan))
    actions["result_name"] = _fix_results(events)
    actions = actions.groupby("period_id").apply(_unify_events).reset_index(drop=True) # 이벤트 병합

    # print("== Actions before conversion to VERSA ==")
    # before_margin = 6
    # after_margin = 8
    # e_id = 72418549.0
    # events["team_name"] = events.team_id.map(df_teams.set_index("team_id")["team_name_ko"])
    # events["player_name"] = events.player_id.map(df_players.set_index("player_id")["player_name"])
    # actions["team_name"] = actions.team_id.map(df_teams.set_index("team_id")["team_name_ko"])
    # actions["player_name"] = actions.player_id.map(df_players.set_index("player_id")["nickname"])
    # actions["jersey_number"] = actions.player_id.map(df_players.set_index("player_id")["jersey_number"])

    # for idx in events[events["event_id"] == e_id].index[:1]:
    #     print(events.loc[idx-before_margin:idx+after_margin].iloc[:, :-9])#[["event_id", "event_types"]].values)
    #     print(events.loc[idx-before_margin:idx+after_margin].iloc[:, :-9][["event_id", "relative_event"]].values)
    # print("== Events after conversion to VERSA ==")
    # print(actions[actions["original_event_id"] == e_id])
    # for idx in actions[actions["original_event_id"] == e_id].index[:1]:
    #     print(actions.loc[idx-before_margin:idx+after_margin])
    # sadas
    
    actions["type_id"] = actions.type_name.apply(lambda x: versaconfig.actiontypes.index(x))
    actions["result_id"] = actions.result_name.apply(lambda x: versaconfig.results.index(x))

    actions = _fix_dribble(actions)
    actions = _fix_clearances(actions)
    actions = _fix_end_location(actions) # interpolate missing end_location

    actions = actions.reset_index(drop=True)
    actions['action_id'] = range(len(actions))

	# Verify that there are no missing values in start_x, start_y, end_x, and end_y columns.
    assert actions[["start_x", "start_y", "end_x", "end_y"]].notna().all().all(), f"Missing values in start_x, start_y, end_x, or end_y columns after location fixing. Please check Game ID {actions.game_id.iloc[0]} for more details."

    return cast(DataFrame[VERSASchema], actions)

def _fix_results(events: pd.DataFrame) -> pd.Series:
    events["result_name"] = np.nan
    
    for _, period_events in events.groupby("period_id"):
        for idx, row in period_events.iterrows():
            type_name = row.event_types.get("event_type", np.nan)
            outcome = row.event_types.get("outcome", np.nan)
            
            if type_name in ["Pass_Freekick", "Shot_Freekick", "Pass_Corner", "Shot_Corner", "Penalty Kick", "Throw-In", "Goal Kick"]:
                # already defined in events.
                if pd.isna(outcome):
                    if idx < len(period_events) - 1:
                        result_name = "Successful" if row.team_id == period_events.at[idx+1, "team_id"] else "Unsuccessful"
                    else:
                        result_name = "Unsuccessful"
                else:
                    result_name = outcome

            elif type_name in ["Catch", "Parry"]:
                # 위 3가지 이벤트는 끝 위치 = 시작 위치 동일
                result_name = "Successful"
            elif type_name in ["Own Goal", "Goal Conceded"]:
                result_name = "Unsuccessful"
            elif type_name in ["Goal"]:
                result_name = "Successful"
            elif type_name in ["Tackle"]:
                result_name = outcome
            elif type_name in ["Intervention", "Interception"]:
                result_name = "Successful"
            elif type_name in ["Pass Received", "Cross Received", "Ball Received", "Recovery"]:
                result_name = "Successful"
            elif type_name in ["Error"]:
                result_name = "Unsuccessful"
            elif type_name in ["Foul"]:
                result_name = "Offside" if outcome == "Offside" else "Unsuccessful"
            elif type_name in ["Foul Won", "Block", "Pause"]:
                result_name = "Successful"
            elif type_name in ["Carry", "Clearance"]:
                result_name = "Successful"
            elif type_name in ["Shot", "Pass", "Cross", "Take-On"]:
                result_name = outcome
            else:
                print(f"type_name: {type_name}, outcome: {outcome}")
                raise ValueError(f"Unexpected value:\n{row}")
            
            events.at[idx, "result_name"] = result_name
            
    return events["result_name"]

def _fix_end_location(actions):
    for _, period_actions in actions.groupby("period_id"):
        for idx, row in period_actions.iterrows():
            if row.type_name in ["Pass_Freekick", "Shot_Freekick", "Pass_Corner", "Shot_Corner", "Penalty Kick", "Throw-In", "Goal Kick"]:
                # 예외 경우: 대부분의 Set Pieces는 Pass or Shot과 동시에 eventype이이 기록되기 때문에 _fix_shot_end_location에서 정의가 가능하다.
                # 그러니 일부 이벤트는 Pass or Shot을 동시에 록하지 않아서 끝 위치가 존재함에도 대체되지가 않는 경우가 존재한다.
                # 또한 Tackle, Duel과 같이 전혀 연관없는 이벤트에도 끝 위치를 기록하는 경우가 존재하므로 이벤트 타입에 따라 끝 위치를 다르게 정의한다
                if pd.isna(row.end_x) or pd.isna(row.end_y):
                    if idx < len(period_actions) - 1:
                        period_actions.at[idx, "end_x"] = period_actions.at[idx+1, "start_x"]
                        period_actions.at[idx, "end_y"] = period_actions.at[idx+1, "start_y"]
                    else:
                        period_actions.at[idx, "end_x"] = row.start_x
                        period_actions.at[idx, "end_y"] = row.start_y
            elif row.type_name in ["Catch", "Parry", "Aerial Clearance"]:
                # 위 3가지 이벤트는 끝 위치 = 시작 위치 동일
                period_actions.at[idx, "end_x"] = row.start_x
                period_actions.at[idx, "end_y"] = row.start_y
            elif row.type_name in ["Defensive Line Support"]:
                # 오프 더 볼 움직임으로 끝 위치 재정의할 수 있을 줄 알았지만 실제로 이전 or 이후 중 어느 위치로 이동하는지 알 수 없음
                # https://www.notion.so/Let-s-See-the-Unseen-9ac6866c529e4ee399b7bd7a5ebab254?pvs=4#4ee0eb3584614e01aacc4f3da1bacdb8
                period_actions.at[idx, "end_x"] = row.start_x
                period_actions.at[idx, "end_y"] = row.start_y
            elif row.type_name in ["Own Goal", "Goal", "Goal Conceded"]:
                # 실책/득점이벤트는 끝 위치가 정의되지 않음
                period_actions.at[idx, "end_x"] = row.start_x
                period_actions.at[idx, "end_y"] = row.start_y
            elif row.type_name in ["Duel", "Tackle", "Intervention", "Interception", "Block"]:
                # 수비이벤트는 끝 위치가 정의되지 않음
                period_actions.at[idx, "end_x"] = row.start_x
                period_actions.at[idx, "end_y"] = row.start_y
            elif row.type_name in ["Pass Received", "Cross Received", "Ball Received", "Recovery"]:
                # Received이벤트는 끝 위치 = 시작위치 동일
                # 오프 더 볼 이벤트인데? 그러나 이전 선수의 움직임을 알 수 없기 때문에 추정 불가능
                period_actions.at[idx, "end_x"] = row.start_x
                period_actions.at[idx, "end_y"] = row.start_y
            elif row.type_name in ["Foul Won", "Error", "Foul", "Handball_Foul", "Foul_Throw", "Deflection", "Offside", "Hit", "Pause"]:
                # 끝 위치가 정의되지 않음
                period_actions.at[idx, "end_x"] = row.start_x
                period_actions.at[idx, "end_y"] = row.start_y
            elif row.type_name in ["Take-On"]:
                # 상대방을 돌파하는 이벤트는 끝 위치가 정의되지 않음
                period_actions.at[idx, "end_x"] = row.start_x
                period_actions.at[idx, "end_y"] = row.start_y
            elif row.type_name in ["Carry", "Clearance", "Shot", "Pass", "Cross"]:
                # 별도 처리
                # Carry: _fix_dribble
                # Clearance: _fix_clearances
                # Shot, Pass, Cross: _convert_pass_locations, _convert_shot_locations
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

def _find_duel_pairs(events: pd.DataFrame, time_threshold_ms: int = 5000) -> pd.DataFrame:
    """
        StatsBomb 데이터의 경우, Foul과 Foul Won이 related_event 정보를 통해 연결되어 있지만, Bepro 데이터의 경우에는 이러한 정보가 존재하지 않음.
        따라서, Foul과 Foul Won 이벤트를 시간차이를 기준으로 매칭하는 작업이 필요함.
        단, Handball_Foul, Foul_Throw와 같이 Foul Won이 존재하지 않는 이벤트의 경우 매칭 대상에서 제외함.
    """
    def _pair_duel_events(period_group: pd.DataFrame) -> pd.DataFrame:
        team_ids = period_group["team_id"].unique()
        is_duel1 = (
            (period_group["team_id"] == team_ids[0]) &
            period_group["event_types"].apply(
                lambda ets: any(e.get("event_type") == "Duel" for e in ets)
            )
        )
        is_duel2 = (
            (period_group["team_id"] == team_ids[1]) &
            period_group["event_types"].apply(
                lambda ets: any(e.get("event_type") == "Duel" for e in ets)
            )
        )

        duel1_events = period_group[is_duel1].reset_index(drop=False) # drop=False: index를 기준으로 병합 및 정렬
        duel2_events = period_group[is_duel2].reset_index(drop=False)
        other_events = period_group[~(is_duel1 | is_duel2)].reset_index(drop=False)

        if duel1_events.empty or duel2_events.empty:
            return period_group

        # Create a cost matrix based on event_time differences: Hungarian algorithm
        # always match 1-to-1 mapping
        cost_matrix = abs(duel1_events["event_time"].values[:, None] - duel2_events["event_time"].values).astype(np.float64)
        cost_matrix[cost_matrix > time_threshold_ms] = 1000 # 매우 큰 값으로 대체하여 매칭되지 않도록 유도. np.inf로 설정시, 모든 값이 np.inf가 되는 경우가 발생하여 에러 발생
        row_ind, col_ind = linear_sum_assignment(cost_matrix)

        paired_indices = [[i, j] for i, j in zip(row_ind, col_ind)] # 중복이 없으므로 제거 불필요
        paired_indices.sort(key=lambda x: abs(duel1_events.at[x[0], "event_time"] - duel2_events.at[x[1], "event_time"]))

        for i, j in paired_indices:
            if abs(duel1_events.at[i, "event_time"] - duel2_events.at[j, "event_time"]) > time_threshold_ms:
                #print(f"Warning: Foul pair time difference exceeds threshold: "
                #      f"{abs(duel1_events.at[i, 'event_time'] - duel2_events.at[j, 'event_time'])} ms "
                #      f"\n{pd.concat([duel1_events.iloc[[i]], duel2_events.iloc[[j]]], ignore_index=True)}")
                pass
            else:
                duel1_events.at[i, "pair_id"] = duel2_events.at[j, "event_id"]
                duel2_events.at[j, "pair_id"] = duel1_events.at[i, "event_id"]

        # Update the original group with paired foul events
        # 주의 사항: 동일한 시점에 발생한 이벤트는 sort_values함수 사용시 순서가 변경될 수 있음
        period_group = pd.concat(
            [other_events, duel1_events, duel2_events], 
            axis=0, ignore_index=True, sort=False
            ).sort_values("index").drop(columns=["index"]).reset_index(drop=True)

        return period_group

    events = events.groupby("period_id").apply(_pair_duel_events)
    return events.reset_index(drop=True)

def _get_relative_info(events: pd.DataFrame) -> pd.DataFrame:
    events["relative_event_id"] = events.relative_event.apply(
            lambda x: x.get("id") if isinstance(x, dict) else np.nan
        )
    for col in ["event_time", "player_id"]:
        events[f"relative_{col}"] = events.relative_event.apply(
            lambda x: x.get(col) if isinstance(x, dict) else np.nan
        )
    
    #events = _find_duel_pairs(events) # Duel이벤트를 pair로 묶는 작업 # TODO: remove duel in versa.
    events = _find_foul_pairs(events) # Foul이벤트를 pair로 묶는 작업
    
    return events

def _find_foul_pairs(events: pd.DataFrame, time_threshold_ms: int = 5000) -> pd.DataFrame:
    """
        StatsBomb 데이터의 경우, Foul과 Foul Won이 related_event 정보를 통해 연결되어 있지만, Bepro 데이터의 경우에는 이러한 정보가 존재하지 않음.
        따라서, Foul과 Foul Won 이벤트를 시간차이를 기준으로 매칭하는 작업이 필요함.
        단, Handball_Foul, Foul_Throw와 같이 Foul Won이 존재하지 않는 이벤트의 경우 매칭 대상에서 제외함.
    """
    def _pair_foul_events(period_group: pd.DataFrame) -> pd.DataFrame:
        is_foul = period_group["event_types"].apply(
            lambda ets: any(
                (e.get("event_type") == "Foul") and 
                (e.get("sub_event_type", "Foul") not in ["Handball Foul", "Foul Throw"]) 
                for e in ets
            )
        )
        is_foul_won = period_group["event_types"].apply(
            lambda ets: any(
                e.get("event_type") == "Foul Won" 
                for e in ets
            )
        )

        foul_events = period_group[is_foul].reset_index(drop=False) # drop=False: index를 기준으로 병합및 정렬
        foul_won_events = period_group[is_foul_won].reset_index(drop=False)
        other_events = period_group[~(is_foul | is_foul_won)].reset_index(drop=False)

        if foul_events.empty or foul_won_events.empty:
            return period_group

        # Create a cost matrix based on event_time differences: Hungarian algorithm
        # always match 1-to-1 mapping
        cost_matrix = abs(foul_events["event_time"].values[:, None] - foul_won_events["event_time"].values).astype(np.float64)
        row_ind, col_ind = linear_sum_assignment(cost_matrix)

        paired_indices = [[i, j] for i, j in zip(row_ind, col_ind)] # 중복이 없으므로 제거 불필요
        paired_indices.sort(key=lambda x: abs(foul_events.at[x[0], "event_time"] - foul_won_events.at[x[1], "event_time"]))

        for i, j in paired_indices:
            if abs(foul_events.at[i, "event_time"] - foul_won_events.at[j, "event_time"]) > time_threshold_ms:
                print(f"Warning: Foul pair time difference exceeds threshold: "
                      f"{abs(foul_events.at[i, 'event_time'] - foul_won_events.at[j, 'event_time'])} ms "
                      f"\n{pd.concat([foul_events.iloc[[i]], foul_won_events.iloc[[j]]], ignore_index=True)}")
            else:
                foul_events.at[i, "relative_event_id"] = foul_won_events.at[j, "event_id"]
                foul_won_events.at[j, "relative_event_id"] = foul_events.at[i, "event_id"]
                                
                foul_events.at[i, "relative_player_id"] = foul_won_events.at[j, "player_id"]
                foul_won_events.at[j, "relative_player_id"] = foul_events.at[i, "player_id"]

        # Update the original group with paired foul events
        # 주의 사항: 동일한 시점에 발생한 이벤트는 sort_values함수 사용시 순서가 변경될 수 있음
        period_group = pd.concat(
            [other_events, foul_events, foul_won_events], 
            axis=0, ignore_index=True, sort=False
            ).sort_values("index").drop(columns=["index"]).reset_index(drop=True)
        return period_group

    events = events.groupby("period_id").apply(_pair_foul_events)
    return events.reset_index(drop=True)
    
def _simplify_received_events(df_events: pd.DataFrame) -> pd.DataFrame:
    """
        Ball Received, Cross Received, Pass Received가 동시에(2개 이상) 등장했을 때, 하나로만 결정
        1) ball_received + cross_received: remove ball_received if prev'event contains cross else remove cross_received
        2) ball_received + pass_received: remove ball_received if prev'event contains pass else remove pass_received
        3) cross_received + pass_received: remove pass_received if prev'event contains cross else remove cross_received
    """

    def simplify_received(event_types):    
        has_pass_received  = any(e.get("event_type") == "Pass Received"  for e in event_types)
        has_cross_received = any(e.get("event_type") == "Cross Received" for e in event_types)
        has_ball_received  = any(e.get("event_type") == "Ball Received"  for e in event_types)

        # 나머지(Received 아닌) 이벤트는 병합X
        others = [e for e in event_types if e.get("event_type") not in ["Ball Received", "Cross Received", "Pass Received"]]

        # 중복되지 않은 경우
        if has_pass_received + has_cross_received + has_ball_received == 1:
            others.append({"event_type": "Ball Received"} if has_ball_received else {"event_type": "Pass Received"})
        # ---- 중복 처리 ----
        elif has_ball_received and (has_pass_received or has_cross_received):
            others.append({"event_type": "Pass Received"})
        elif has_cross_received and has_pass_received:
            others.append({"event_type": "Pass Received"})
        else:
            pass # 모두 없는 경우
        
        return others

    df_events["event_types"] = df_events["event_types"].apply(simplify_received)
    
    return df_events

def _convert_versa_events(df_events: pd.DataFrame) -> pd.DataFrame:
    df_events["event_types"] = df_events["event_types"].apply(_simplify_foul_events) # 중복해서 기록되는 foul이벤트 정보를 simplify하는 작업
    df_events = _simplify_received_events(df_events) # 중복해서 기록되는 received이벤트 정보를 simplify하는 작업

    df_events["event_types"] = df_events["event_types"].apply(_convert_setpiece_events) # Pass(or Shot) + Set Piece가 결합된 정보를 simplify하는 작업
    df_events["event_types"] = df_events["event_types"].apply(_convert_save_events)
    df_events["event_types"] = df_events["event_types"].apply(_convert_pass_events) # Pass, Cross 이벤트 정보를 분리하는 작업
    df_events["event_types"] = df_events["event_types"].apply(_convert_carry_events) # Step-in 이벤트 정보를 Carry로 변경하는 작업
    df_events["event_types"] = df_events["event_types"].apply(_convert_block_events) # Hit / Deflection 이벤트 정보를 Deflection로 변경하는 작업
    df_events["event_types"] = df_events["event_types"].apply(_convert_ball_received_events) # Ball Received 이벤트를 Recovery로 변경하는 작업
    df_events["event_types"] = df_events["event_types"].apply(_convert_goal_miss_events) # Low Quality / Off Target 이벤트 정보를 goal miss로 변경하는 작업
    df_events["event_types"] = df_events["event_types"].apply(_convert_foul_events) # Offside 이벤트 정보를 Foul 이벤트로 변경하는 작
    
    return df_events

def _simplify_foul_events(event_types: list) -> list:
    has_foul = any(e.get("event_type") == "Foul"  for e in event_types) 
    has_yellow_card = any(e.get("sub_event_type") == "Yellow Card"  for e in event_types) 
    has_red_card = any(e.get("sub_event_type") == "Red Card"  for e in event_types)   
    
    # 나머지(Foul 아닌) 이벤트는 그대로 두고
    others = [e for e in event_types if e.get("event_type") != "Foul"]

    if has_foul:
        outcome = (
            "Second_Yellow_Card" if has_yellow_card and has_red_card else
            "Direct_Red_Card" if has_red_card else
            "Yellow_Card" if has_yellow_card else
            "Unsuccessful" # Card를 받지 않은 Foul
        )

        # sub_event_type이 yellow_card or red_card인 경우, sub_event_type 정보를 Foul로 대체
        sub_event_type = next((e for e in event_types if e.get("sub_event_type") in ["Foul", "Handball Foul", "Foul Throw"]), {})
        others.append({"event_type": "Foul", "sub_event_type": sub_event_type.get("sub_event_type", "Foul"), "outcome": outcome})

    return others

def _convert_setpiece_events(event_types: list) -> list:
    """
    Pass + Set piece or Shot + Set piece과 같은 이벤트는 동일한 특성을 갖는 이벤트이므로 병합

    예외 사항 4가지
    1. game_id=48978, event_id=68453562: Throw-In인데, Pass이벤트가 존재하지 않아서 결과정보가 없음. TODO: 기록하지 않은 원본 데이터 문제?
    2. game_id=26362, event_id=44370166: Throw-In인데, Pass이벤트가 존재하지 않아서 결과정보가 없음. TODO: 기록하지 않은 원본 데이터 문제?
    3. game_id=85795, event_id=89077983: Penalty Kick인데, 동일 팀 선수가 페널티 박스 안으로 먼저 들어가면서 반칙이 선언되어서 결과정보가 없음
    4. game_id=26428, event_id=47399388: Pass & Throw-In & Ball Received인데, Ball Received이벤트가 존재할 수가 없는 현상이기 때문에 Ball Received액션은 해당 함수에서 제거됨
    """

    set_piece = next((e for e in event_types if e.get("event_type") == "Set Piece"), {})
    outcome_event = next((e for e in event_types if e.get("event_type") in ["Pass", "Shot"]), {})

    if set_piece:
        if set_piece.get("sub_event_type") in ["Freekick", "Corner"]:
            event_types = [{
                "event_type": f'{outcome_event.get("event_type")}_{set_piece.get("sub_event_type")}',
                "cross": outcome_event.get("cross"),           # set-piece에는 cross정보가 존재하지 않음
                "outcome": outcome_event.get("outcome", None), # set-piece에는 outcome정보가 존재하지 않음
            }]
        elif set_piece.get("sub_event_type") in ["Penalty Kick", "Throw-In", "Goal Kick"]:
            event_types = [{
                "event_type": set_piece.get("sub_event_type"),
                "cross": outcome_event.get("cross"),
                "outcome": outcome_event.get("outcome", None),
            }]
        else:
            raise ValueError(f"Unexpected value(only 5 subEventType): {event_types}")
        
    return event_types

def _convert_save_events(event_types: list) -> list:
    """
    Save -> Carry or Parry로 세분화
    """
    return [
        {**event, "event_type": event.get("sub_event_type")} if event.get("event_type") == "Save" else event
        for event in event_types
    ]

def _convert_pass_events(event_types: list) -> list:
    """
    Pass 이벤트와 Cross 이벤트를 분리
    """

    return [
        {**event, "event_type": "Cross"} if (event.get("event_type") == "Pass") and event.get("cross", False) else event
        for event in event_types
    ]

def _convert_carry_events(event_types: list) -> list:
    """
    Step-in 이벤트를 Carry로 변경
    """

    return [
        {**event, "event_type": "Carry"} if event.get("event_type") == "Step-in" else event
        for event in event_types
    ]

def _convert_block_events(event_types: list) -> list:
    """
    Hit 이벤트를 Deflection로 변경
    """
               
    return [
        {**event, "event_type": "Block"} if event.get("event_type") in ["Hit", "Deflection"] else event
        for event in event_types
    ]

def _convert_ball_received_events(event_types: list) -> list:
    """
    Ball Received 이벤트를 Recovery로 변경
    """

    return [
        {**event, "event_type": "Recovery"} if event.get("event_type") == "Ball Received" else event
        for event in event_types
    ]

def _convert_foul_events(event_types: list) -> list:
    """
    Offside 이벤트 정보를 Foul 이벤트로 변경하는 작업
    """

    return [
        {**event, "event_type": "Foul", "outcome": "Offside"} if event.get("event_type") == "Offside" else event
        for event in event_types
    ]
    
def _convert_goal_miss_events(event_types: list) -> list:
    """
    Low Quality / Off Target 이벤트 정보를 goal miss로 변경하는 작업
    """
    
    return [
        {**event, "outcome": "Goal Miss"} if event.get("outcome") in ["Low Quality Shot"]
        else {**event, "outcome": "Unsuccessful"} if event.get("outcome") in ["On Target", "Off Target", "Keeper Rush-Out"]
        else event
        for event in event_types
    ]

def _convert_exception_events(events: pd.DataFrame) -> pd.DataFrame:
    """
    원본 이벤트 데이터에 존재하는 잘못 기록된 데이터 / 수정이 불가능한 예외적인 이벤트 처리
    """

    # case1: Catch + Handball Foul로 잘못 기록된 이벤트
    # 영상(13분, 석현준 슛팅 -> 이창근 선방): https://www.youtube.com/watch?v=CNlLxxQgpSY
    # 핸드볼 파울 제거
    except_event1 = events[
        (events["game_id"] == 49039) &
        (events["event_id"] == 57186334)
    ]
    if not except_event1.empty:
        events.loc[except_event1.index, "event_types"] = events.loc[except_event1.index].apply(
                lambda _: [{'event_type': 'Save', 'sub_event_type': 'Catch'}], axis=1
            )
        print(f"Exception event fixed: game_id=49039, event_id=57186334\n{events.loc[except_event1.index].event_types.values[0]}")
    
    # case2: Interception + Intervention로 잘못 기록된 이벤트
    # 영상: 존재하지 않음
    except_event2 = events[
        (events["game_id"] == 26705) &
        (events["event_id"] == 47101262)
    ]
    if not except_event2.empty:
        events.loc[except_event2.index, "event_types"] = events.loc[except_event2.index].apply(
                lambda _: [{'event_type': 'Pass', 'outcome': 'Successful', 'cross': False, 'key_pass': False, 'assist': False}, 
                          #{'event_type': 'Duel', 'sub_event_type': 'Aerial', 'outcome': 'Successful'}, 
                          {'event_type': 'Interception'}], axis=1
        )
        print(f"Exception event fixed: game_id=26705, event_id=47101262\n{events.loc[except_event2.index].event_types.values[0]}")

    # case3: Interception + Intervention로 잘못 기록된 이벤트
    # 영상: 존재하지 않음
    except_event3 = events[
        (events["game_id"] == 26558) &
        (events["event_id"] == 38793075)
    ]
    if not except_event3.empty:
        events.loc[except_event3.index, "event_types"] = events.loc[except_event3.index].apply(
                lambda _: [{'event_type': 'Pass', 'outcome': 'Successful', 'cross': False, 'key_pass': False, 'assist': False}, 
                          #{'event_type': 'Duel', 'sub_event_type': 'Aerial', 'outcome': 'Successful'}, 
                          {'event_type': 'Interception'}], axis=1
        )
        print(f"Exception event fixed: game_id=26558, event_id=38793075\n{events.loc[except_event3.index].event_types.values[0]}")

    return events

def _drop_advantage(df_actions: pd.DataFrame) -> pd.DataFrame:
    """
    Advantage 이벤트 제거
    """
    foul_actions = df_actions[df_actions["type_name"].isin(["Foul"])]

    drop_idx = []
    for _, foul_row in foul_actions.iterrows():
        next_actions = df_actions[
            (df_actions.index > foul_row.name) & 
            (df_actions["period_id"] == foul_row["period_id"]) & 
            (df_actions["type_name"] != "Foul") # Foul ~ Setpiece 사이에 항의하는 Foul이 등장하는 경우 제외
        ]
        if not next_actions.empty and next_actions["type_name"].iloc[0] not in SETPIECE_LIKE:
            drop_idx.append(foul_row.name)

            #print(f"\n파울 삭제({foul_row.name}): Foul 이후 세트피스가 등장하지 않아 Advantage로 간주\n"
            #    f"{df_actions.iloc[max(0, foul_row.name - 2): foul_row.name + 3][PRINT_COLS]}")

    df_actions = df_actions.drop(index=drop_idx).reset_index(drop=True)
    return df_actions

# _fix_dribble : Update the end position of dribble events based on their success or failure.
# If the dribble failed, the end position is set to the position of the next event.
# If the dribble succeeded, the end position is set to the position of the next event that is not a tackle or interception.
def _fix_dribble(df_actions: pd.DataFrame) -> pd.DataFrame:
    next_actions = spadl.base.shift_with_edge_fix(df_actions, shift_value=-1)

    failed_tackle = (
        (next_actions['type_id'] == versa.actiontypes.index('Tackle')) &
        (next_actions['result_name'] == "Unsuccessful")
    )
    failed_interception = (
        (next_actions['type_id'] == versa.actiontypes.index('Interception')) &
        (next_actions['result_name'] == "Unsuccessful")
    )

    same_team = df_actions.team_id == next_actions.team_id
    failed_defensive = (failed_tackle | failed_interception) & ~same_team

    # next_actions : 실패한 수비가 아닌 이벤트의 위치를 드리블의 끝 위치로 활용하고자하는 목적
    next_actions = next_actions.mask(failed_defensive)[["start_x", "start_y"]].bfill()

    selector_dribble = df_actions.type_id == versa.actiontypes.index("Carry")

    df_actions.loc[selector_dribble, "end_x"] = next_actions.loc[selector_dribble, "start_x"].values
    df_actions.loc[selector_dribble, "end_y"] = next_actions.loc[selector_dribble, "start_y"].values

    return df_actions

def _parse_event(df_events: pd.DataFrame) -> pd.DataFrame:
    """
    하나의 이벤트(row)에 여러 이벤트 타입이 들어있는 경우,
    우선순위에 따라 정렬 후 이벤트를 하나씩 분할해
    여러 row로 복제해 주는 함수.
    """
    
    priority_map = versa.priority_map

    new_rows = []
    for _, row in df_events.iterrows():
        event_list = row["event_types"]
     
        sorted_event_list = sorted(event_list, key=lambda e: priority_map.get(e["event_type"]))
        
        # Debugging: 동일한 우선순위를 가진 이벤트가 있으면 오류
        priorities = [priority_map.get(e["event_type"]) for e in sorted_event_list]
        if len(priorities) != len(set(priorities)):
            print(row)
            raise ValueError(f"Duplicate priority values found for events: {event_list}")
        
        new_rows.extend([
            {**row.to_dict(), "event_types": event}
            for event in sorted_event_list
        ])

    return pd.DataFrame(new_rows)