import numpy as np
import pandas as pd  # type: ignore
import datatools.representation.versa as versa
from datatools.representation.versa.config import PRINT_COLS

def shift_with_edge_fix(actions: pd.DataFrame, shift_value: int) -> pd.DataFrame:
    """
    Shift each group by a specified value and fill NaN only in the first or last row.
    Does not alter NaN values in the middle of the group to avoid affecting naturally missing data.
    """

    shift_action = actions.groupby("period_id").shift(shift_value)

    if shift_value < 0:
        # When shifting upwards, last row gets NaN, so fill it with the original last value
        fill_indices = actions.groupby("period_id").tail(abs(shift_value)).index
    else:
        # When shifting downwards, first row gets NaN, so fill it with the original first value
        fill_indices = actions.groupby("period_id").head(abs(shift_value)).index

    # Fill the NaN rows with the corresponding original values
    shift_action.loc[fill_indices] = actions.loc[fill_indices]
    shift_action["period_id"] = actions["period_id"]

    return shift_action

def _fix_clearances(actions: pd.DataFrame) -> pd.DataFrame:
    next_actions = shift_with_edge_fix(actions, shift_value=-1)

    clearance_idx = actions.type_id == versa.config.actiontypes.index("Clearance")

    actions.loc[clearance_idx, "end_x"] = next_actions.loc[clearance_idx, "start_x"].values
    actions.loc[clearance_idx, "end_y"] = next_actions.loc[clearance_idx, "start_y"].values

    return actions

def _fix_direction_of_play(actions: pd.DataFrame, home_team_id: int) -> pd.DataFrame:
    away_idx = (actions.team_id != home_team_id).values
    for col in ["start_x", "end_x"]:
        actions.loc[away_idx, col] = versa.config.field_length - actions[away_idx][col].values
    for col in ["start_y", "end_y"]:
        actions.loc[away_idx, col] = versa.config.field_width - actions[away_idx][col].values

    return actions

def _unify_events(actions: pd.DataFrame, window_size: int = 10) -> pd.DataFrame:    

    def apply_unification(window, idx):
        prev, cur, next = window.loc[:idx-1], window.loc[idx], window.loc[idx+1:]

        if cur.type_name in ["Shot_Corner", "Shot", "Shot_Freekick", "Penalty Kick"]: # Shot (Goal) + Goal Conceded 병합
            # if exist Goal Conceded in next events, merge to Goal with Goal Conceded
            if (cur.result_name == "Goal") and ("Goal Conceded" in next.type_name.values):
                goal_conceded_idx = next[next["type_name"] == "Goal Conceded"].index[0]
                kwargs = {
                    "original_event_id": cur.original_event_id,

                    # Time: 사이에 발생한 이벤트가 존재하므로, 이후 이벤트 기준으로 설정 (ex. Goal -> Tackle -> Goal Conceded)
                    "period_id": next.at[goal_conceded_idx, "period_id"],
                    "time_seconds": next.at[goal_conceded_idx, "time_seconds"],
                    "relative_time_seconds": next.at[goal_conceded_idx, "time_seconds"],

                    # Relative info: Goal Conceded의 original_event_id, team_id, player_id로 설정 (Goalkeeper)
                    "relative_event_id": next.at[goal_conceded_idx, "original_event_id"], 
                    "relative_team_id": next.at[goal_conceded_idx, "team_id"],    
                    "relative_player_id": next.at[goal_conceded_idx, "player_id"],

                    # Player info: Goal 이벤트의 team_id, player_id로 설정 (득점에 성공한 선수)
                    "team_id": cur.team_id, 
                    "player_id": cur.player_id,
                                                  
                    "start_x": cur.end_x,
                    "start_y": cur.end_y,
                    "end_x": cur.end_x,
                    "end_y": cur.end_y,

                    "type_name": "Goal",
                    "result_name": "Successful",           
                }
                goal = _create_new_event(window, idx=idx, **kwargs)   
                window = pd.concat(
                    [prev, pd.DataFrame([cur]), next.loc[: goal_conceded_idx-1], goal, next.loc[goal_conceded_idx+1:]],
                    axis=0, ignore_index=False, sort=False
                )
            elif (cur.result_name == "Goal") and ("Goal Conceded" in prev.type_name.values):
                goal_conceded_idx = prev[prev["type_name"] == "Goal Conceded"].index[0]
                
                kwargs = {
                    "original_event_id": cur.original_event_id,

                    # Time: 사이에 발생한 이벤트가 존재하므로, 이후 이벤트 기준으로 설정 (ex. Goal Conceded -> Tackle -> Goal)
                    "period_id": cur.period_id,
                    "time_seconds": cur.time_seconds,
                    "relative_time_seconds": cur.time_seconds,

                    # Relative info: Goal Conceded의 original_event_id, team_id, player_id로 설정 (Goalkeeper)
                    "relative_event_id": prev.at[goal_conceded_idx, "original_event_id"], 
                    "relative_team_id": prev.at[goal_conceded_idx, "team_id"],
                    "relative_player_id": prev.at[goal_conceded_idx, "player_id"],

                    # Player info: Goal 이벤트의 team_id, player_id로 설정 (득점에 성공한 선수)
                    "team_id": cur.team_id,   
                    "player_id": cur.player_id,
                    
                    "start_x": cur.end_x,
                    "start_y": cur.end_y,
                    "end_x": cur.end_x,
                    "end_y": cur.end_y,

                    "type_name": "Goal",
                    "result_name": "Successful",
                }

                goal = _create_new_event(window, idx=idx, **kwargs)
                window = pd.concat(
                    [prev, pd.DataFrame([cur]), next.loc[: goal_conceded_idx-1], goal, next.loc[goal_conceded_idx+1:]],
                    axis=0, ignore_index=False, sort=False
                )  
            else:
                # only merge Goal event without Goal Conceded.
                pass
        elif cur.type_name == "Own Goal": # Own Goal + Goal Conceded 병합
            if "Goal Conceded" in next.type_name.values: # Own Goal -> Goal Conceded
                goal_conceded_idx = next[next["type_name"] == "Goal Conceded"].index[0]

                kwargs = {
                    "original_event_id": cur.original_event_id,

                    # Time: 사이에 발생한 이벤트가 존재하므로 이후 이벤트 기준으로 설정 (ex. Own Goal -> Tackle -> Goal Conceded)
                    "period_id": next.at[goal_conceded_idx, "period_id"],
                    "time_seconds": next.at[goal_conceded_idx, "time_seconds"],
                    "relative_time_seconds": next.at[goal_conceded_idx, "time_seconds"],

                    # Relative info: Goal Conceded의 original_event_id, team_id, player_id로 설정 (Goalkeeper)
                    "relative_event_id": next.at[goal_conceded_idx, "original_event_id"], 
                    "relative_time_seconds": next.at[goal_conceded_idx, "time_seconds"],
                    "relative_team_id": next.at[goal_conceded_idx, "team_id"],      
                    "relative_player_id": next.at[goal_conceded_idx, "player_id"],

                    # Relative info: Goal Conceded의 original_event_id, team_id, player_id로 설정 (Goalkeeper)
                    "team_id": cur.team_id,
                    "player_id": cur.player_id,

                    "start_x": cur.end_x,   
                    "start_y": cur.end_y,
                    "end_x": cur.end_x,
                    "end_y": cur.end_y,

                    "type_name": "Own Goal",
                    "result_name": "Successful",
                }

                own_goal = _create_new_event(window, idx=idx, **kwargs)
                window = pd.concat(
                    [prev, next.loc[: goal_conceded_idx-1], own_goal, next.loc[goal_conceded_idx+1:]],
                    axis=0, ignore_index=False, sort=False
                )
            elif "Goal Conceded" in prev.type_name.values: # Goal Conceded -> Own Goal
                goal_conceded_idx = prev[prev["type_name"] == "Goal Conceded"].index[0]

                kwargs = {
                    "original_event_id": cur.original_event_id,

                    # Time: 사이에 발생한 이벤트가 존재하므로 이후 이벤트 기준으로 설정 (ex. Goal Conceded -> Tackle -> Own Goal)
                    "period_id": cur.period_id,
                    "time_seconds": cur.time_seconds,
                    "relative_time_seconds": cur.time_seconds,

                    # Relative info: Goal Conceded의 original_event_id, team_id, player_id로 설정 (Goalkeeper)
                    "relative_event_id": prev.at[goal_conceded_idx, "original_event_id"], 
                    "relative_team_id": prev.at[goal_conceded_idx, "team_id"],
                    "relative_player_id": prev.at[goal_conceded_idx, "player_id"],

                    # Player info: Own Goal 이벤트의 team_id, player_id로 설정 (득점에 성공한 선수)
                    "team_id": cur.team_id,
                    "player_id": cur.player_id,

                    "start_x": cur.end_x,
                    "start_y": cur.end_y,
                    "end_x": cur.end_x,
                    "end_y": cur.end_y,

                    "type_name": "Own Goal",
                    "result_name": "Successful",
                }

                own_goal = _create_new_event(window, idx=idx, **kwargs)
                window = pd.concat(
                    [prev.loc[: goal_conceded_idx-1], own_goal, prev.loc[goal_conceded_idx+1:], next],
                    axis=0, ignore_index=False, sort=False
                )
            else:
                print(f"Warning: Goal Conceded event not found for Own Goal at index {idx}. Own Goal event will be kept without merging.\n{window}")
        elif (cur.type_name == "Foul") and (cur.result_name != "Offside") and pd.notna(cur.relative_event_id): # 항의 / 오프사이드 파울은 relative 정보가 없음.
            foul_won_idx = next[
                (next["original_event_id"] == cur.relative_event_id) &
                (next["type_name"] == "Foul Won")
            ].index[0]

            # 사이 액션 중 항의(추가 경고)하는 foul만 살리고 나머지 제거
            inter_events = window.loc[idx+1: foul_won_idx-1]
            protest_after_foul = inter_events[inter_events["type_name"] == "Foul"] 

            # 대부분의 정보는 Foul 기준으로 병합하지만, 발생한 시점 & 위치는 먼저 발생한 이벤트 기준 (Foul)으로 설정
            kwargs = {
                "original_event_id": cur.original_event_id,
                
                "relative_event_id": next.at[foul_won_idx, "original_event_id"],
                "relative_time_seconds": next.at[foul_won_idx, "time_seconds"],
                "relative_team_id": next.at[foul_won_idx, "team_id"],
                "relative_player_id": next.at[foul_won_idx, "player_id"],
                
                "type_name": "Foul",
            }

            foul = _create_new_event(window, idx=idx, **kwargs)
            window = pd.concat(
                # [prev, foul, protest_after_foul, window.loc[foul_won_idx+1:]], 
                [prev, foul, window.loc[foul_won_idx+1:]], # TODO: remove protest_foul in versa.
                axis=0, ignore_index=False, sort=False
            )
        elif (cur.type_name == "Foul Won") and pd.notna(cur.relative_event_id): # 항의하는 파울은 reactor 정보가 NaN
            foul_idx = next[
                (next["original_event_id"] == cur.relative_event_id) &
                (next["type_name"] == "Foul")
            ].index[0]

            # 사이 액션 중 항의하는 foul만 살리고 나머지 제거
            inter_events = window.loc[idx+1: foul_idx-1]
            protest_after_foul = inter_events[inter_events["type_name"] == "Foul"] 

            # 대부분의 정보는 Foul 기준으로 병합하지만, 발생한 시점 & 위치는 먼저 발생한 이벤트 기준 (Foul Won)으로 설정
            kwargs = {
                "original_event_id": next.at[foul_idx, "original_event_id"],

                "team_id": next.at[foul_idx, "team_id"],
                "player_id": next.at[foul_idx, "player_id"],
                
                "relative_event_id": cur.original_event_id, 
                "relative_time_seconds": cur.time_seconds,
                "relative_team_id": cur.team_id,
                "relative_player_id": cur.player_id,

                "start_x": next.at[foul_idx, "start_x"],
                "start_y": next.at[foul_idx, "start_y"],
                "end_x": next.at[foul_idx, "end_x"],
                "end_y": next.at[foul_idx, "end_y"],

                "type_name": "Foul",
                "result_name": "Unsuccessful",
            }

            foul = _create_new_event(window, idx=idx, **kwargs)
            window = pd.concat(
                # [prev, foul, protest_after_foul, window.loc[foul_idx+1:]], 
                [prev, foul, window.loc[foul_idx+1:]], # TODO: remove protest_foul in versa.
                axis=0, ignore_index=False, sort=False
            )
        # elif (cur.type_name == "Duel") and pd.notna(cur.pair_id): # TODO: remove duel in versa.
        #     # Duel사이에 발생하는 이벤트 재조정 및 통합(주의사항: 시퀀스 형태로 정렬된 방식도 고려해야함)
        #     duel_idx2 = next[
        #         (next["original_event_id"] == cur.pair_id) &
        #         (next["type_name"] == "Duel")   
        #     ].index[0]

        #     # Duel에서 승리한 선수를 기준으로 병합. actor=승리자, reactor=패자
        #     # 이유: 시퀀스 데이터에는 경합에서 승리한 Duel이벤트만 존재하기 때문임(패배한 Duel이벤트는 시퀀스 데이터에 포함하지 않음)
        #     if cur.result_name == "Successful":
        #         winner, loser = cur, next.loc[duel_idx2]
        #     elif next.at[duel_idx2, "result_name"] == "Successful":
        #         winner, loser = next.loc[duel_idx2], cur
        #     else:
        #         # 경쟁에 승리한 선수가 없으면 첫번째 선수를 임의로 actor로 설정
        #         # 추후 result_name이 "Unsuccessful"인 Duel 이벤트는 분석에서 제외 가능
        #         winner, loser = cur, next.loc[duel_idx2]

        #     kwargs = {
        #         "original_event_id": winner.original_event_id,

        #         "period_id": cur.period_id,
        #         "time_seconds": cur.time_seconds, # 시간은 첫번째 Duel 이벤트 기준: 시계열 정렬을 위해

        #         "team_id": winner.team_id,
        #         "player_id": winner.player_id,
        #         "reactor_team_id": loser.team_id,
        #         "reactor_player_id": loser.player_id,

        #         "start_x": winner.start_x,
        #         "start_y": winner.start_y,
        #         "end_x": winner.end_x,
        #         "end_y": winner.end_y,

        #         "type_name": "Duel",
        #         "type_id": versa.actiontypes.index("Duel"),
        #         "pair_id": loser.original_event_id,
        #     }
        #     duel = _create_new_event(window, idx=idx, **kwargs)

        #     # Duel과 병합되면, 그 외 시퀀스 데이터보다 먼저 발생
        #     # ex) Pass -> Duel(성공) -> Pass Received -> Duel(실패): Pass -> Duel(패스 도중 경합) -> Pass Received
        #     window = pd.concat(
        #         [prev, duel, next.loc[idx+1:duel_idx2-1], next.loc[duel_idx2+1:]],
        #         axis=0, ignore_index=False, sort=False
        #     )
        #     return window
        # elif cur.type_name == "Offside": # merge offside into foul in versa.
        #     setpiece_like = [
        #         "Pass_Freekick",
        #         "Shot_Freekick",
        #         "Pass_Corner",
        #         "Shot_Corner"
        #         "Penalty Kick",
        #         "Throw-In",
        #         "Goal Kick",
        #     ]

        #     if any(next['type_name'].isin(setpiece_like)):
        #         setpiece_idx = next[next["type_name"].isin(setpiece_like)].index[0] 

        #         # 사이 액션 중 foul만 살리고 나머지는 제거
        #         inter_events = window.loc[idx+1: setpiece_idx-1]
        #         foul_events = inter_events[inter_events["type_name"].isin(["Foul", "Foul Won"])]
                
        #         window = pd.concat(
        #             [prev, window.loc[[idx]], foul_events, window.loc[setpiece_idx:]], 
        #             axis=0, ignore_index=False, sort=False
        #         )
        else: # 병합 조건이 없는 이벤트
            pass

        return window

    def _create_new_event(w, idx, **kwargs):
        # Set default event values 
        new_event = {
            "game_id": w.at[idx, "game_id"],
            "original_event_id": np.nan,
            "action_id": np.nan,

            "period_id": w.at[idx, "period_id"],
            "time_seconds": w.at[idx, "time_seconds"],
            "relative_time_seconds": w.at[idx, "relative_time_seconds"],

            "team_id": w.at[idx, "team_id"],
            "player_id": w.at[idx, "player_id"],
            
            "relative_event_id": w.at[idx, "original_event_id"],
            "relative_team_id": w.at[idx, "relative_team_id"],
            "relative_player_id": w.at[idx, "relative_player_id"],

            "type_name": w.at[idx, "type_name"],
            "result_name": w.at[idx, "result_name"],
            
            "start_x": w.at[idx, "start_x"],
            "start_y": w.at[idx, "start_y"],
            "end_x": w.at[idx, "end_x"],
            "end_y": w.at[idx, "end_y"],
        }

        # Update event values with updated event information (kawargs)
        for key, value in kwargs.items():
            new_event[key] = value

        return pd.DataFrame([new_event])
    
    def _drop_unrelated_events(df_actions: pd.DataFrame) -> pd.DataFrame:
        foul_won_cond = df_actions['type_name'] == 'Foul Won'
        goal_conceded_cond = df_actions['type_name'] == 'Goal Conceded'
        unrelated_actions = df_actions[foul_won_cond | goal_conceded_cond]
        if not unrelated_actions.empty:
            print(f"\nDropping unrelated actions (Goal Conceded and Foul Won)")
            for idx in unrelated_actions.index:
                print(f"\n==== Dropping event at index {idx} ====")
                print(df_actions.loc[idx-4:idx+5])

        return df_actions[~(foul_won_cond | goal_conceded_cond)].reset_index(drop=True)

    actions = actions.reset_index(drop=True)
    # why use stack structure instead of loop (e.g, for, while) ?
    # if generate or modify event, need to revalidate from current event
    idx_stack = list(actions.index)[::-1] 
    while idx_stack:
        idx = idx_stack.pop()

        # create a window table
        min_window_idx, max_window_idx = max(0, idx-window_size), min(len(actions), idx+window_size+1)
        window = actions.loc[min_window_idx: max_window_idx]

        # Unification module: Goal, Own Goal, Duel, Foul, Foul Won, Offside 병합
        if window.at[idx, "type_name"] in ["Shot_Corner", "Shot", "Shot_Freekick", "Penalty Kick",
                                            "Own Goal", "Foul", "Foul Won", "Duel", "Offside"]:

            window = apply_unification(window, idx)
            actions = pd.concat(
                [actions.loc[:min_window_idx-1], window, actions.loc[max_window_idx+1:]], 
                axis=0, ignore_index=False, sort=False
            ).reset_index(drop=True)

            idx_stack = list(actions.index)[:idx:-1]
    
    actions = _drop_unrelated_events(actions)
    return actions.reset_index(drop=True)
