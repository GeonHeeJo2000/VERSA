import numpy as np
import pandas as pd
import datatools.representation.versa as versa
from .config import (
    SETPIECE_LIKE, 
    SHOT_LIKE, 
    PASS_LIKE, 
    POSSESSION_LIKE, 
    ON_BALL_LIKE, 
    SELF_LOOP_LIKE, 
    EXIST_END_LOC_LIKE, 
    PRINT_COLS, 
    RECEIVE_LIKE,
    MARGIN_TIME_SECONDS,
    KICK_OFF_CIRCLE_RADIUS,
    PAUSE_LIKE,
)
# Define Transition Conditions
class ErrorHandler:
    def __init__(self):
        self.team_ids = []
        self.player_ids = []
    
    def set_teams(self, teams):
        self.team_ids = teams
    def set_players(self, players):
        self.player_ids = players

    def _get_context(self, window, idx):
        try:
            prev = window.loc[:idx-1] # 이전 이벤트
        except:
            print(f"Empty previous events\n{window[PRINT_COLS]}")
            prev = pd.DataFrame()
        cur = window.loc[idx]     # 현재 이벤트(현재 state에서 발생할 수 없는 이벤트)

        try:
            next = window.loc[idx+1:] # 이벤트 시퀀스 검증을 위함
        except:
            print(f"Empty next events\n{window[PRINT_COLS]}")
            next = pd.DataFrame()

        return prev, cur, next
    
    def _create_new_event(self, window, idx, **kwargs):
        prev, cur, next = self._get_context(window, idx)

        # Set default event values 
        new_event = {
            "game_id": cur.game_id,
            "original_event_id": np.nan,
            "action_id": np.nan,

            "period_id": cur.period_id,
            "time_seconds": cur.time_seconds,
            "relative_time_seconds": np.nan,

            "team_id": cur.team_id,
            "player_id": cur.player_id,
            "relative_player_id": np.nan,
            "reactor_team_id": np.nan,
            "reactor_player_id": np.nan,

            "type_name": cur.type_name,
            "type_id": versa.actiontypes.index(cur.type_name),
            "result_name": np.nan,
            "relative_id": np.nan,
            "pair_id": np.nan,

            "start_x": cur.start_x,
            "start_y": cur.start_y,
            "end_x": cur.end_x,
            "end_y": cur.end_y,
            "dx": cur.dx,
            "dy": cur.dy,
        }

        # Update event values with updated event information (kwargs)
        for key, value in kwargs.items():
            new_event[key] = value

        return pd.DataFrame([new_event])

    def _impute_closest_previous_time(self, window, idx):
        """이전 이벤트 시점에 가깝게 time_seconds 보간."""
        prev, cur, _ = self._get_context(window, idx)
        if prev.empty:
            return cur.time_seconds
        else:
            return min(prev.iloc[-1].time_seconds + MARGIN_TIME_SECONDS, (prev.iloc[-1].time_seconds + cur.time_seconds) / 2)

    def _impute_closest_next_time(self, window, idx):
        """다음 이벤트 시점에 가깝게 time_seconds 보간."""
        _, cur, next = self._get_context(window, idx)
        if next.empty:
            return cur.time_seconds
        else:
            return max(next.iloc[0].time_seconds - MARGIN_TIME_SECONDS, (cur.time_seconds + next.iloc[0].time_seconds) / 2)
    
    def _impute_backward_from_current(self, window, idx):
        """현재 이벤트 시점에서 이전 방향으로 time_seconds 보간."""
        prev, cur, _ = self._get_context(window, idx)
        if prev.empty:
            return cur.time_seconds
        else:
            return max(cur.time_seconds - MARGIN_TIME_SECONDS, (prev.iloc[-1].time_seconds + cur.time_seconds) / 2)
        
    def _impute_forward_from_current(self, window, idx):
        """현재 이벤트 시점에서 이후 방향으로 time_seconds 보간."""
        _, cur, next = self._get_context(window, idx)
        if next.empty:
            return cur.time_seconds
        else:
            return min(cur.time_seconds + MARGIN_TIME_SECONDS, (cur.time_seconds + next.iloc[0].time_seconds) / 2)

    
    def _impute_out_event(self, window, idx):
        """
            세트피스 이전에 발생하는 가상의 'Out' 이벤트 정보(위치, 시간)를 보간.
            세트피스 이전에 발생한 이벤트(e.g, block, deflection)가 명확한 end_location 를 갖지 않는 경우, 'Out' 이벤트를 생성하여 데이터의 연속성을 확보.

            - 위치 보간: 이전 이벤트의 끝 위치가 없는 경우, x좌표는 세트피스가 발생한 측면을 기준으로 보간. y좌표는 이전 이벤트의 시작 y좌표로 보간
            - 시간 보간: 이전 이벤트의 끝 시간이 없는 경우, 이전 이벤트 발생 시간과 근접한 시간으로 보간. 단, 세트피스가 발생한 시간은 넘지 않도록 조정.

            Returns:
                tuple[float, float, float]: 보간된 'Out' 이벤트의 x좌표, y좌표, 시간(초).
        """

        prev, cur, next = self._get_context(window, idx)
        prev = prev[~prev["type_name"].isin(SELF_LOOP_LIKE)].iloc[-1] # self-loop 이벤트 제외하고 이전 이벤트 고려

        team_id, player_id = prev.team_id, prev.player_id

        if prev.type_name in EXIST_END_LOC_LIKE:
            out_start_x, out_start_y = prev.end_x, prev.end_y
        else:
            out_start_x = 0 if cur.start_x < versa.config.field_length / 2 else versa.config.field_length # 세트피스가 발생한 측면을 기준으로 x좌표 보간
            out_start_y = prev.start_y

        if pd.isna(prev.relative_time_seconds):
            out_time = self._impute_closest_previous_time(window, idx)
        else:
            out_time = prev.relative_time_seconds
        
        prev, cur, next = self._get_context(window, idx)
        return team_id, player_id, out_start_x, out_start_y, out_time
        
    def check_Pass_Freekick(self, current_state, window, idx):
        return window, None
                                                 
    def check_Shot_Freekick(self, current_state, window, idx):
        return window, None
    
    def check_Pass_Corner(self, current_state, window, idx):
        """
            Corner Kick 이전에 발생하는 가상의 'Out' 이벤트를 생성.
        """
        handler_type = None
        prev, cur, next = self._get_context(window, idx)
        if current_state in ["in_transition", "in_possession", "ball_neutral", "post_shot"]:
            team_id, player_id, start_x, start_y, time_seconds = self._impute_out_event(window, idx)
            kwargs = {
                "time_seconds": time_seconds,

                "team_id": team_id,
                "player_id": player_id,

                "type_name": "Out",
                "type_id": versa.actiontypes.index("Out"),

                "start_x": start_x,
                "start_y": start_y,
                "end_x": start_x,
                "end_y": start_y,
                "dx": 0,
                "dy": 0,
            }
            new_df = self._create_new_event(window, idx=idx, **kwargs)

            window = pd.concat(
                [prev, new_df, pd.DataFrame([cur]), next], 
                axis=0, ignore_index=False, sort=False
            )
            handler_type = "Insert"
        elif current_state == "kick_off":
            return self.handle_kick_off(window, idx)
        else:
            raise ValueError(f"에러({idx}): {current_state}에서 {cur.type_name}가 발생할 수 없다.\n{window[PRINT_COLS]}")
        
        return window, handler_type
    
    def check_Shot_Corner(self, current_state, window, idx):
        return self.check_Pass_Corner(current_state, window, idx)
    
    def check_Penalty_Kick(self, current_state, window, idx):
        return window, None

    def check_Throw_In(self, current_state, window, idx):
        """
            Throw-In 이전에 발생하는 가상의 'Out' 이벤트를 생성.

            check_Pass_Corner, check_Shot_Corner와 다르게, Out 이벤트의 위치는 Throw-In 이벤트의 위치로 동일하게 설정 가능,
        """
        handler_type = None
        prev, cur, next = self._get_context(window, idx)
        if current_state in ["in_transition", "in_possession", "ball_neutral", "post_shot"]:
            team_id, player_id, _, _, time_seconds = self._impute_out_event(window, idx)
            kwargs = {
                "time_seconds": time_seconds,

                "team_id": team_id,
                "player_id": player_id,

                "type_name": "Out",
                "type_id": versa.actiontypes.index("Out"),

                "start_x": cur.start_x,     
                "start_y": cur.start_y,
                "end_x": cur.start_x,
                "end_y": cur.start_y,
                "dx": 0,
                "dy": 0,
            }
            new_df = self._create_new_event(window, idx=idx, **kwargs)     

            window = pd.concat(
                [prev, new_df, pd.DataFrame([cur]), next], 
                axis=0, ignore_index=False, sort=False
            )
            handler_type = "Insert"
        elif current_state == "kick_off":
            return self.handle_kick_off(window, idx)
        else:
            raise ValueError(f"\n에러({idx}):{current_state}에서 Throw-In이 발생할 수 없다.\n{window[PRINT_COLS]}")
        
        return window, handler_type
    
    def check_Goal_Kick(self, current_state, window, idx):
        return self.check_Pass_Corner(current_state, window, idx)

    def check_Catch(self, current_state, window, idx):
        return window, None

    def check_Parry(self, current_state, window, idx):
        return window, None

    def check_Own_Goal(self, current_state, window, idx):
        return window, None

    def check_Goal(self, current_state, window, idx):
        return window, None

    def check_Goal_Conceded(self, current_state, window, idx):
        '''
        Goal Conceded는 Goal(or Own Goal)과 병합된 이벤트이기 때문에 발생하지 않는데, error handler가 작동함
        1. Goal Conceded 이후에 Goal이 존재하는 경우, Goal Conceded과 병합
        2. Goal Conceded 이후에 Own Goal이 존재하는 경우, Goal Conceded과 병합
        3. Goal Conceded 이후에 Goal, Own Goal이 존재하지 않는 경우. ex) game_id=76055, event_id=74437410
        그러나 에러가 발생한 경우, Goal(Own Goal)이전에 Shot, Goal이 존재하지 않는 것이기 때문에 Shot, Goal이벤트를 생성해야할 필요가 있음.
        But, 원본 이벤트 데이터를 보면 Goal Conceded 이후에 득점으로 이어진 Shot이 존재하고 있었음.
        TODO: 선수 or 위치를 예측할 수 있을까? 자살골일 수도 있고?
        '''
        handler_type = None
        prev, cur, next = self._get_context(window, idx)    

        shot = next[(next["type_name"] == "Shot") & (next["result_name"] == "Goal")]
        owngoal = next[next["type_name"] == "Own Goal"]

        if not shot.empty:
            # Shot가 Goal Conceded이전에 발생하지 않아서 병합되지 않은 경우(순서문제)
            shot_idx = shot.index[0]
            
            # Shot + Goal은 동일한 시점에 발생
            kwargs = {
                "time_seconds": shot.at[shot_idx, "time_seconds"],

                "team_id": shot.at[shot_idx, "team_id"],
                "player_id": shot.at[shot_idx, "player_id"],
                "reactor_team_id": cur.team_id,    # goal conceded 선수(goalkeeper)
                "reactor_player_id": cur.player_id,

                "type_name": "Goal",
                "type_id": versa.actiontypes.index("Goal"),
                "pair_id": cur.original_event_id, # goal conceded event_id

                "start_x": shot.at[shot_idx, "end_x"],
                "start_y": shot.at[shot_idx, "end_y"],
                "end_x": shot.at[shot_idx, "end_x"],
                "end_y": shot.at[shot_idx, "end_y"],
                "dx": 0,
                "dy": 0,
            }
            goal = self._create_new_event(window, idx=idx, **kwargs) 
            window = pd.concat(
                [prev, next.loc[:shot_idx], goal, next.loc[shot_idx+1:]],
                axis=0, ignore_index=False, sort=False
            )
            handler_type = "Modify" # Goal Conceded -> Goal로 변경
        elif not owngoal.empty:
            # Own Goal이 Goal Conceded이전에 발생하지 않아서 병합되지 않은 경우, 두 이벤트 병합
            owngoal_idx = owngoal.index[0]

            next.at[owngoal_idx, "reactor_team_id"] = cur.team_id
            next.at[owngoal_idx, "reactor_player_id"] = cur.player_id
            window = pd.concat(
                [prev, next],
                axis=0, ignore_index=False, sort=False
            )
            handler_type = "Delete" # Goal Conceded 삭제. 이후 Own Goal 이벤트가 Goal Conceded 역할 수행
        else: # 득점한 이벤트가 존재하지 않는 경우
            # IN-transition state에서는 일단 In-possession state로 가는 trigger(액션)을 생성 or 처리해야함
            if current_state == "in_transition":
                """
                    이전 이벤트에 성공한 패스가 있다면, 무조건 received 이벤트가 발생해야하는 것이므로 중간에 tackle, block이 껴있든 말든 received 이벤트를 생성한다.
                    이전 이벤트에 실패한 패스가 있다면, 
                """
                pass_like = prev[prev["type_name"].isin(PASS_LIKE)]

                if not pass_like.empty and pass_like.iloc[-1].result_name == "Successful":  
                    # 성공한 패스이면, 그 사이에 어떤 이벤트(block, tackle...)가 끼어있든 received가 있어야한다.
                    receive = window[
                        (window["original_event_id"] == pass_like.iloc[-1].relative_id) &
                        (window["type_name"] == "Pass Received")
                    ]
                    if len(receive) > 1:
                        raise ValueError(f"에러({idx}): {current_state}에서 성공한 패스 이후에 Pass Received 이벤트는 1개여야 한다.\n{window[PRINT_COLS]}")            
                    elif len(receive) == 1:
                        received_idx = receive.index[0]

                        if received_idx > idx:
                            # 현재 이벤트 이후에 received 이벤트가 존재하는 경우, received 이벤트를 현재 이벤트 앞으로 이동시킨다.
                            next.at[received_idx, "time_seconds"] = self._impute_closest_previous_time(window, idx)
                            window = pd.concat(
                                [prev, next.loc[[received_idx]], pd.DataFrame([cur]), next.drop(index=received_idx)],
                                axis=0, ignore_index=False, sort=False
                            )
                            print(f"\nSwap({idx}): {current_state}에서 성공한 패스 이후에 존재하는 Pass Received가 현재 Pass 앞으로 이동됩니다.\n{window[PRINT_COLS]}")
                            handler_type= "Swap"
                        elif received_idx < idx:
                            # 현재 이벤트 이전에 received 이벤트가 존재하는 경우, 현재 시점과 아무 연관도 없는 이벤트임
                            window = pd.concat(
                                [prev.drop(index=received_idx), pd.DataFrame([cur]), next],
                                axis=0, ignore_index=False, sort=False
                            )
                            handler_type= "Swap"
                            print(f"\n보류({idx}): {current_state}에서 성공한 패스 이후에 이미 존재하는 Pass Received는 현재 Pass와 아무 연관이 없으므로 삭제됩니다.\n{window[PRINT_COLS]}")
                            raise ValueError("추후 디버깅")
                            kwargs = {
                                "time_seconds": self._impute_closest_previous_time(window, idx),
                                "type_name": "Recovery",
                                "type_id": versa.actiontypes.index("Recovery"),
                                
                                "start_x": cur.start_x,
                                "start_y": cur.start_y,
                                "end_x": cur.start_x,   
                                "end_y": cur.start_y,
                                "dx": 0,
                                "dy": 0,
                            }
                            new_df = self._create_new_event(window, idx=idx,**kwargs)
                            window = pd.concat(
                                [prev, new_df, pd.DataFrame([cur]), next],
                                axis=0, ignore_index=False, sort=False
                            )
                        else:
                            raise ValueError(f"에러({idx}): {current_state}에서 성공한 패스 이후에 Pass Received 이벤트의 인덱스가 현재 인덱스와 동일할 수 없다.\n{window[PRINT_COLS]}")
                    else: 
                        # received가 존재하지 않는 경우
                        kwargs = {
                            "original_event_id": f"{pass_like.iloc[-1].original_event_id}_received", # 성공한 패스는 relative_id 기반으로 상태 전이를 검사하므로 임의의 값 부여
                            "time_seconds": self._impute_backward_from_current(window, idx), # Pass Received 이벤트가 발생하기 직전의 시간으로 설정

                            "type_name": "Pass Received",
                            "type_id": versa.actiontypes.index("Pass Received"),
                            
                            "start_x": pass_like.iloc[-1].end_x, 
                            "start_y": pass_like.iloc[-1].end_y,
                            "end_x": pass_like.iloc[-1].end_x,
                            "end_y": pass_like.iloc[-1].end_y,
                            "dx": 0,
                            "dy": 0,
                        }

                        # 주의사항: Pass Received 이벤트를 생성할 경우, 항상 이에 대응되는 Pass 이벤트의 relative_* 정보도 업데이트 필요
                        new_df = self._create_new_event(window, idx=idx,**kwargs) 
                        prev.loc[pass_like.iloc[-1].name, ["relative_player_id", "relative_team_id", "relative_id"]] = new_df[["player_id", "team_id", "original_event_id"]].values[0]
                        window = pd.concat(
                            [prev, new_df, pd.DataFrame([cur]), next],
                            axis=0, ignore_index=False, sort=False
                        )  
                        handler_type = "Insert"
                        print(f"\n생성({idx}): {current_state}에서 성공한 패스 이후에 Pass Received 이벤트가 생성됩니다.\n{window[PRINT_COLS]}")
                elif not pass_like.empty and pass_like.result_name.iloc[-1] == "Unsuccessful": 
                    # 실패한 패스이후 상대팀이 공을 소유한 경우, interception or recovery 이벤트를 생성한다.
                    # 주의 사항: 실패한 pass_like과 현재 이벤트(Pass) 사이에 다른 이벤트가 존재해도 팀이 다르면 interception
                    # ex1) 실패한 Pass(A팀) -> Pass(B팀)의 경우, 실패한 Pass(A팀) -> interception(B팀) -> Pass(B팀)
                    # ex2) 실패한 Pass(A팀) -> block(B) -> Pass(B팀)의 경우, 실패한 Pass(A팀) -> block(B) -> interception(B팀) -> Pass(B팀)
                    pass_team_id = pass_like.iloc[-1].team_id
                    opponet_team_id = [team_id for team_id in self.team_ids if team_id != pass_team_id][0]
                    
                    if cur.team_id == pass_team_id:
                        kwargs = {
                            "type_name": "Recovery",
                            "type_id": versa.actiontypes.index("Recovery"),
                            
                            "start_x": cur.start_x,
                            "start_y": cur.start_y,
                            "end_x": cur.start_x, 
                            "end_y": cur.start_y,
                            "dx": 0,
                            "dy": 0,
                        }
                    elif cur.team_id == opponet_team_id:
                        kwargs = {
                            "type_name": "Interception",
                            "type_id": versa.actiontypes.index("Interception"),

                            "start_x": cur.start_x,
                            "start_y": cur.start_y,
                            "end_x": cur.start_x,
                            "end_y": cur.start_y,
                            "dx": 0,
                            "dy": 0,
                        }
                    else:
                        # pass_like의 팀 정보가 결측치인 경우, pass_like 이전 공을 소유한 이벤트를 추적하여 recovery or interception 구분
                        prev_possession_like = prev[
                            (prev['type_name'].isin(POSSESSION_LIKE)) &
                            (prev.index < pass_like.iloc[-1].name) # pass_like 이전 이벤트만 고려
                        ]
                        if not prev_possession_like.empty and prev_possession_like.iloc[-1].team_id == cur.team_id:
                            kwargs = {
                                "type_name": "Recovery",
                                "type_id": versa.actiontypes.index("Recovery"),
                                
                                "start_x": cur.start_x,
                                "start_y": cur.start_y,
                                "end_x": cur.start_x, 
                                "end_y": cur.start_y,
                                "dx": 0,
                                "dy": 0,
                            }
                        elif not prev_possession_like.empty and prev_possession_like.iloc[-1].team_id == opponet_team_id:
                            kwargs = {
                                "type_name": "Interception",
                                "type_id": versa.actiontypes.index("Interception"),

                                "start_x": cur.start_x,
                                "start_y": cur.start_y,
                                "end_x": cur.start_x,
                                "end_y": cur.start_y,
                                "dx": 0,
                                "dy": 0,
                            }
                        else:
                            raise ValueError(f"에러({idx}): {current_state}에서 Recovery or Interception 구분 불가. \
                                            pass_like 팀 ID: {pass_team_id}, 현재 이벤트 팀 ID: {cur.team_id}, opponet 팀 ID: {opponet_team_id} \
                                            \n{window[PRINT_COLS]}")
                    
                    new_df = self._create_new_event(window, idx=idx,**kwargs)
                    window = pd.concat(
                        [prev, new_df, pd.DataFrame([cur]), next],
                        axis=0, ignore_index=False, sort=False
                    )
                    handler_type = "Insert"
                else:
                    if not pass_like.empty:
                        # 패스의 결과가 명확하지 않은 경우, pass_like의 팀과 현재 이벤트의 팀을 비교하여 recovery or interception 생성
                        pass_team_id = pass_like.iloc[-1].team_id
                        opponet_team_id = [team_id for team_id in self.team_ids if team_id != pass_team_id][0]
                        
                        if cur.team_id == pass_team_id:
                            kwargs = {
                                "type_name": "Recovery",
                                "type_id": versa.actiontypes.index("Recovery"),
                                
                                "start_x": cur.start_x,
                                "start_y": cur.start_y,
                                "end_x": cur.start_x, 
                                "end_y": cur.start_y,
                                "dx": 0,
                                "dy": 0,
                            }
                        elif cur.team_id == opponet_team_id:
                            kwargs = {
                                "type_name": "Interception",
                                "type_id": versa.actiontypes.index("Interception"),

                                "start_x": cur.start_x,
                                "start_y": cur.start_y,
                                "end_x": cur.start_x,
                                "end_y": cur.start_y,
                                "dx": 0,
                                "dy": 0,
                            }
                        else:
                            # pass_like의 팀 정보가 결측치인 경우, pass_like 이전 공을 소유한 이벤트를 추적하여 recovery or interception 구분
                            prev_possession_like = prev[
                                (prev['type_name'].isin(POSSESSION_LIKE)) &
                                (prev.index < pass_like.iloc[-1].name) # pass_like 이전 이벤트만 고려
                            ]
                            if not prev_possession_like.empty and prev_possession_like.iloc[-1].team_id == cur.team_id:
                                kwargs = {
                                    "type_name": "Recovery",
                                    "type_id": versa.actiontypes.index("Recovery"),
                                    
                                    "start_x": cur.start_x,
                                    "start_y": cur.start_y,
                                    "end_x": cur.start_x, 
                                    "end_y": cur.start_y,
                                    "dx": 0,
                                    "dy": 0,
                                }
                            elif not prev_possession_like.empty and prev_possession_like.iloc[-1].team_id == opponet_team_id:
                                kwargs = {
                                    "type_name": "Interception",
                                    "type_id": versa.actiontypes.index("Interception"),

                                    "start_x": cur.start_x,
                                    "start_y": cur.start_y,
                                    "end_x": cur.start_x,
                                    "end_y": cur.start_y,
                                    "dx": 0,
                                    "dy": 0,
                                }
                            else:
                                raise ValueError(f"에러({idx}): {current_state}에서 Recovery or Interception 구분 불가. \
                                                pass_like 팀 ID: {pass_team_id}, 현재 이벤트 팀 ID: {cur.team_id}, opponet 팀 ID: {opponet_team_id} \
                                                \n{window[PRINT_COLS]}")
                        
                        new_df = self._create_new_event(window, idx=idx,**kwargs)
                        window = pd.concat(
                            [prev, new_df, pd.DataFrame([cur]), next],
                            axis=0, ignore_index=False, sort=False
                        )
                        handler_type = "Insert"
                    else:
                        raise ValueError(f"에러({idx}): {current_state}에서 Pass 이전에 반드시 Pass Like 이벤트가 존재해야 합니다.\n{window[PRINT_COLS]}")
            elif current_state == "in_possession":
                # Goal Conceded 이전에 on-the-ball 액션을 수행한 선수가 Goal을 시도한 선수라고 가정
                on_the_ball_before = prev[prev['type_name'].isin(ON_BALL_LIKE + RECEIVE_LIKE)]
                if on_the_ball_before.empty:
                    print(f"보류({idx}): {current_state}에서 Goal Concede가 발생한 경우, on-ball이 존재해야 합니다.\n{window[PRINT_COLS]}")
                    return window, None
    
                kwargs = {
                    "time_seconds": on_the_ball_before.iloc[-1].time_seconds,

                    "team_id": on_the_ball_before.iloc[-1].team_id,
                    "player_id": on_the_ball_before.iloc[-1].player_id,

                    "type_name": "Shot",
                    "type_id": versa.actiontypes.index("Shot"),
                    "result_name": "Goal",

                    "start_x": on_the_ball_before.iloc[-1].start_x,                # TODO: 예상되는 이벤트데이터의 위치 예측?
                    "start_y": on_the_ball_before.iloc[-1].start_y,
                    "end_x": cur.start_x,   # goal conceded location            
                    "end_y": cur.start_y,   # goal conceded location
                    "dx": cur.start_x - on_the_ball_before.iloc[-1].start_x,
                    "dy": cur.start_y - on_the_ball_before.iloc[-1].start_y,
                }
                shot = self._create_new_event(window, idx=idx, **kwargs)

                kwargs = {
                    "time_seconds": on_the_ball_before.iloc[-1].time_seconds,

                    "team_id": on_the_ball_before.iloc[-1].team_id,
                    "player_id": on_the_ball_before.iloc[-1].player_id,
                    "reactor_team_id": cur.team_id, # goal conceded 선수(goalkeeper)
                    "reactor_player_id": cur.player_id,

                    "type_name": "Goal",
                    "type_id": versa.actiontypes.index("Goal"),
                    "pair_id": cur.original_event_id, # goal conceded event_id

                    "start_x": cur.start_x,                
                    "start_y": cur.start_y,
                    "end_x": cur.start_x,
                    "end_y": cur.start_y,
                    "dx": 0,
                    "dy": 0,
                }
                goal = self._create_new_event(window, idx=idx, **kwargs)

                kwargs = {
                    "time_seconds": on_the_ball_before.iloc[-1].time_seconds,

                    "team_id": on_the_ball_before.iloc[-1].team_id,
                    "player_id": on_the_ball_before.iloc[-1].player_id,
                    "reactor_team_id": cur.team_id,
                    "reactor_player_id": cur.player_id,

                    "type_name": "Own Goal",
                    "type_id": versa.actiontypes.index("Own Goal"),
                    "pair_id": cur.original_event_id, # goal conceded event_id

                    "start_x": on_the_ball_before.iloc[-1].start_x,                
                    "start_y": on_the_ball_before.iloc[-1].start_y,
                    "end_x": on_the_ball_before.iloc[-1].start_x,                       
                    "end_y": on_the_ball_before.iloc[-1].start_y,
                    "dx": 0,
                    "dy": 0.
                }
                owngoal = self._create_new_event(window, idx=idx, **kwargs)
    

                if on_the_ball_before.iloc[-1].team_id == cur.team_id: 
                    # on_ball 액션을 수행한 선수과 키퍼가 동일한 팀인 경우 자책골        
                    window = pd.concat(
                        [prev, owngoal, next],
                        axis=0, ignore_index=False, sort=False
                    )
                else:
                    window = pd.concat(
                        [prev, shot, goal, next],
                        axis=0, ignore_index=False, sort=False
                    )
                handler_type = "Insert"
            elif current_state == "kick_off":
                window = pd.concat(
                    [prev, next],
                    axis=0, ignore_index=False, sort=False
                )
                handler_type = "Delete"
                print(f"\n삭제({idx}): {current_state}에서 이미 득점 상태 전이가 완료되었기 때문에 Goal Conceded가 중복으로 기록이 되었다.\n{window[PRINT_COLS]}")
            else:
                raise ValueError(f"에러({idx}): {current_state}에서 Goal Conceded 이후에 득점한 이벤트가 존재하지 않는 경우, Shot, Goal이벤트를 생성해야 합니다.\n{window[PRINT_COLS]}")

        return window, handler_type
    
    def check_Defensive_Line_Support(self, current_state, window, idx):
        handler_type = None
        prev, cur, next = self._get_context(window, idx)
        
        if current_state in ["in_transition", "ball_neutral", "post_shot"]: 
            if cur.result_name == "Successful":
                # goalkeeper가 catch 이후에 on-the-ball 액션을 수행하는 경우
                next_not_self_loop_after_keeper = next[~next['type_name'].isin(SELF_LOOP_LIKE)]

                if next_not_self_loop_after_keeper.empty:
                    kwargs = {
                        "type_name": "Catch",
                        "type_id": versa.actiontypes.index("Catch"),
                    }
                elif (
                    (not next_not_self_loop_after_keeper.empty) and
                    (next_not_self_loop_after_keeper.iloc[0].type_name in ON_BALL_LIKE) and 
                    (cur.player_id == next_not_self_loop_after_keeper.iloc[0].player_id)
                ): # 명확한 on-the-ball 액션이 존재하는 경우에만 Catch 생성
                    kwargs = {
                        "type_name": "Catch",
                        "type_id": versa.actiontypes.index("Catch"),
                    }
                else:
                    kwargs = {
                        "type_name": "Parry",
                        "type_id": versa.actiontypes.index("Parry"),
                    }
                new_df = self._create_new_event(window, idx=idx, **kwargs)
                window = pd.concat(
                    [prev, pd.DataFrame([cur]), new_df, next],
                    axis=0, ignore_index=False, sort=False
                )
                handler_type = "Insert"
            else:
                raise ValueError(f"\n에러({idx}): {current_state}에서 {cur.type_name}가 실패할 경우 조건 없이 self-loop이 발생하기 때문에 "
                                f"Error Handler가 작동하지 않아야 함.\n{window[PRINT_COLS]}")
        elif current_state == "in_possession":
            if cur.result_name == "Successful":
                # goalkeeper가 catch 이후에 on-the-ball 액션을 수행하는 경우
                possession_like_before = prev[prev['type_name'].isin(POSSESSION_LIKE)]
                opponent_team_id = [team_id for team_id in self.team_ids if team_id != cur.team_id][0]
                next_not_self_loop_after_keeper = next[~next['type_name'].isin(SELF_LOOP_LIKE)]
                
                # 이전 이벤트에서 상대팀이 공을 소유한 경우에만 Interception or Intervention 생성
                if not possession_like_before.empty and possession_like_before.iloc[-1].team_id == opponent_team_id:
                    if next_not_self_loop_after_keeper.empty:
                        kwargs = {
                            "type_name": "Interception",
                            "type_id": versa.actiontypes.index("Interception"),
                        }              
                    elif (
                        (not next_not_self_loop_after_keeper.empty) and 
                        (next_not_self_loop_after_keeper.iloc[0].type_name in ON_BALL_LIKE) and
                        (cur.player_id == next_not_self_loop_after_keeper.iloc[0].player_id)
                    ): # 명확한 on-the-ball 액션이 존재하는 경우에만 Interception 생성
                        kwargs = {
                            "type_name": "Interception",
                            "type_id": versa.actiontypes.index("Interception"),
                        }
                    else:
                        kwargs = {
                            "type_name": "Intervention",
                            "type_id": versa.actiontypes.index("Intervention"),
                        }
                    new_df = self._create_new_event(window, idx=idx, **kwargs)
                    window = pd.concat(
                        [prev, pd.DataFrame([cur]), new_df, next],
                        axis=0, ignore_index=False, sort=False
                    )
                    handler_type = "Insert"
                elif not possession_like_before.empty and possession_like_before.iloc[-1].team_id == cur.team_id:
                    kwargs = {
                        "time_seconds": self._impute_backward_from_current(window, idx),

                        "team_id": possession_like_before.iloc[-1].team_id,
                        "player_id": possession_like_before.iloc[-1].player_id,

                        "type_name": "Error",
                        "type_id": versa.actiontypes.index("Error"),

                        "start_x": possession_like_before.iloc[-1].end_x,
                        "start_y": possession_like_before.iloc[-1].end_y,
                        "end_x": possession_like_before.iloc[-1].end_x,
                        "end_y": possession_like_before.iloc[-1].end_y,
                        "dx": 0,
                        "dy": 0,
                    }
                    new_df = self._create_new_event(window, idx=idx, **kwargs)
                    window = pd.concat(
                        [prev, new_df, pd.DataFrame([cur]), next],
                        axis=0, ignore_index=False, sort=False
                    )
                    handler_type = "Insert"
                    print(f"\n삽입({idx}): {current_state}에서 Defensive Line Support 이전에 공을 소유한 액션이 존재하지 않아 Error 이벤트를 삽입합니다.\n{window[PRINT_COLS]}")
                else:
                    raise ValueError(f"에러({idx}): {current_state}에서 Defensive Line Support 이전에 반드시 상대팀이 공을 소유한 이벤트가 존재해야 합니다.\n{window[PRINT_COLS]}")
            else:
                raise ValueError(f"\n에러({idx}): {current_state}에서 {cur.type_name}가 실패할 경우 조건 없이 self-loop이 발생하기 때문에 "
                                f"Error Handler가 작동하지 않아야 함.\n{window[PRINT_COLS]}")
        else:
            raise ValueError(f"에러({idx}): {current_state}에서 Defensive Line Support가 발생할 수 없다.\n{window[PRINT_COLS]}")
        return window, handler_type

    def check_Aerial_Clearance(self, current_state, window, idx):
        handler_type = None
        prev, cur, next = self._get_context(window, idx)

        if current_state in ["in_transition", "ball_neutral", "post_shot"]:
            if cur.result_name == "Successful":
                # goalkeeper가 catch 이후에 on-the-ball 액션을 수행하는 경우
                next_not_self_loop_after_keeper = next[~next['type_name'].isin(SELF_LOOP_LIKE)]

                if next_not_self_loop_after_keeper.empty:
                    kwargs = {
                        "type_name": "Catch",
                        "type_id": versa.actiontypes.index("Catch"),
                    }
                elif (
                    (not next_not_self_loop_after_keeper.empty) and
                    (next_not_self_loop_after_keeper.iloc[0].type_name in ON_BALL_LIKE) and 
                    (cur.player_id == next_not_self_loop_after_keeper.iloc[0].player_id)
                ): # 명확한 on-the-ball 액션이 존재하는 경우에만 Catch 생성
                    kwargs = {
                        "type_name": "Catch",
                        "type_id": versa.actiontypes.index("Catch"),
                    }
                else:
                    kwargs = {
                        "type_name": "Parry",
                        "type_id": versa.actiontypes.index("Parry"),
                    }
                new_df = self._create_new_event(window, idx=idx, **kwargs)
                window = pd.concat(
                    [prev, pd.DataFrame([cur]), new_df, next],
                    axis=0, ignore_index=False, sort=False
                )
                handler_type = "Insert"
            else:
                raise ValueError(f"\n에러({idx}): {current_state}에서 {cur.type_name}가 실패할 경우 조건 없이 self-loop이 발생하기 때문에 "
                                f"Error Handler가 작동하지 않아야 함.\n{window[PRINT_COLS]}")
        elif current_state == "in_possession":
            # In-possession 상태에서 Aerial Clearance는 발생할 수 없으므로 이전에 In-possession 상태로 전이시킨 액션이 존재해야함
            # 그리고 해당 전이된 액션의 실수로 인해 Aerial Clearance가 발생했으므로, 해당 액션 이후에 Error 이벤트를 삽입
            prev_not_self_loop = prev[~prev['type_name'].isin(SELF_LOOP_LIKE)]
            if prev_not_self_loop.empty:
                raise ValueError(f"에러({idx}): {current_state}에서 Aerial Clearance 이전에 self-loop이 아닌 액션이 존재해야 합니다.\n{window[PRINT_COLS]}")
            else:
                if prev_not_self_loop.iloc[-1].type_name in POSSESSION_LIKE:
                    kwargs = {
                        "time_seconds": self._impute_backward_from_current(window, idx),

                        "team_id": prev_not_self_loop.iloc[-1].team_id,
                        "player_id": prev_not_self_loop.iloc[-1].player_id,

                        "type_name": "Error",
                        "type_id": versa.actiontypes.index("Error"),

                        "start_x": prev_not_self_loop.iloc[-1].end_x,
                        "start_y": prev_not_self_loop.iloc[-1].end_y,
                        "end_x": prev_not_self_loop.iloc[-1].end_x,
                        "end_y": prev_not_self_loop.iloc[-1].end_y,
                        "dx": 0,
                        "dy": 0,
                    }
                    new_df = self._create_new_event(window, idx=idx, **kwargs)
                    window = pd.concat(
                        [prev, new_df, pd.DataFrame([cur]), next],
                        axis=0, ignore_index=False, sort=False
                    )
                    handler_type = "Insert"
                    print(f"\n삽입({idx}): {current_state}에서 Aerial Clearance 이전에 공을 소유한 액션이 존재하지 않아 Error 이벤트를 삽입합니다.\n{window[PRINT_COLS]}")
                else:
                    raise ValueError(f"에러({idx}): {current_state}에서 Aerial Clearance 이전에 공을 소유한 액션이 존재해야 합니다.\n{window[PRINT_COLS]}")
        elif current_state == "kick_off":
            window = pd.concat(
                [prev, next],
                axis=0, ignore_index=False, sort=False
            )
            handler_type = "Delete"
            print(f"\n삭제({idx}): {current_state}에서 이미 상태 전이가 완료되었기 때문에 Aerial Clearance가 중복으로 기록이 되었다.\n{window[PRINT_COLS]}")
        else:
            raise ValueError(f"에러({idx}): {current_state}에서 Aerial Clearance가 발생할 수 없다.\n{window[PRINT_COLS]}")

        return window, handler_type

    def check_Duel(self, current_state, window, idx):
        handler_type = None
        prev, cur, next = self._get_context(window, idx)

        if current_state == "post_shot":
            return self.check_Pass(current_state, window, idx)
        elif current_state == "kick_off":
            return self.handle_kick_off(window, idx)
        elif current_state == "set_piece":
            return self.remove_event_after_set_piece(current_state, window, idx)
        else:
            raise ValueError(f"에러({idx}): {current_state}에서 Duel이 발생할 수 없다.\n{window[PRINT_COLS]}")
        
        return window, handler_type

    def check_Tackle(self, current_state, window, idx):
        handler_type = None
        prev, cur, next = self._get_context(window, idx)
        
        on_the_ball_after_tackle = next[next['type_name'].isin(ON_BALL_LIKE)]

        if current_state == "in_transition":
            if cur.result_name == "Successful": # 성공한 태클의 경우, Interception or Intervention
                # interception_cond: 공을 명확하게 회수한 후, on_ball 액션을 이어간 경우만, 인터셉션으로 간주. 
                # on_ball 액션없이 바로 뺏긴 경우도 Interception이 가능하지만, 문제는 바로 뺏긴 경우 이를 구분할 수 있는 수단이 없음
                # 따라서 versa에서는 명확한 온 볼 액션의 유무로 인터셉션 여부를 판단
                interception_cond = (
                    (not on_the_ball_after_tackle.empty) and
                    (cur.player_id == on_the_ball_after_tackle.iloc[0].player_id) 
                )
                if interception_cond: 
                    kwargs = {
                        "type_name": "Interception",   
                        "type_id": versa.actiontypes.index("Interception"),

                        "start_x": cur.start_x,
                        "start_y": cur.start_y,
                        "end_x": cur.start_x,
                        "end_y": cur.start_y,
                        "dx": 0,
                        "dy": 0,
                    }
                    new_df = self._create_new_event(window, idx=idx, **kwargs)   
                else: # intervention_cond 
                    kwargs = {
                        "type_name": "Intervention",
                        "type_id": versa.actiontypes.index("Intervention"),

                        "start_x": cur.start_x,
                        "start_y": cur.start_y,
                        "end_x": cur.start_x,
                        "end_y": cur.start_y,
                        "dx": 0,
                        "dy": 0,
                    }
                    new_df = self._create_new_event(window, idx=idx, **kwargs)
                window = pd.concat(
                    [prev, pd.DataFrame([cur]), new_df, next],
                    axis=0, ignore_index=False, sort=False
                ) 
                handler_type = "Insert"
            else:
                raise ValueError(f"에러({idx}): {current_state}에서 Tackle이 실패할 경우 조건 없이 self-loop이 발생하기 때문에 "
                                 f"Error Handler가 작동하지 않아야 함.\n{window[PRINT_COLS]}")
        elif current_state == "in_possession":
            if cur.result_name == "Successful":
                interception_cond = (
                    (not on_the_ball_after_tackle.empty) and
                    (cur.player_id == on_the_ball_after_tackle.iloc[0].player_id) 
                )
                if interception_cond:
                    kwargs = {
                        "type_name": "Interception",
                        "type_id": versa.actiontypes.index("Interception"),

                        "start_x": cur.start_x,
                        "start_y": cur.start_y,
                        "end_x": cur.start_x,
                        "end_y": cur.start_y,
                        "dx": 0,
                        "dy": 0,
                    }
                    new_df = self._create_new_event(window, idx=idx, **kwargs)   
                else:
                    kwargs = {
                        "type_name": "Intervention",
                        "type_id": versa.actiontypes.index("Intervention"),

                        "start_x": cur.start_x,
                        "start_y": cur.start_y,
                        "end_x": cur.start_x,
                        "end_y": cur.start_y,
                        "dx": 0,
                        "dy": 0,
                    }
                    new_df = self._create_new_event(window, idx=idx, **kwargs)       
                window = pd.concat(
                    [prev, pd.DataFrame([cur]), new_df, next],
                    axis=0, ignore_index=False, sort=False
                )
                handler_type = "Insert"
            else:
                raise ValueError(f"에러({idx}): {current_state}에서 Tackle이 실패할 경우 조건 없이 self-loop이 발생하기 때문에 "
                                 f"Error Handler가 작동하지 않아야 함.\n{window[PRINT_COLS]}")
        elif current_state == "ball_neutral":
            if cur.result_name == "Successful":
                interception_cond = (
                    (not on_the_ball_after_tackle.empty) and
                    (cur.player_id == on_the_ball_after_tackle.iloc[0].player_id) 
                )

                if interception_cond:
                    kwargs = {
                        "type_name": "Interception",
                        "type_id": versa.actiontypes.index("Interception"),

                        "start_x": cur.start_x,
                        "start_y": cur.start_y,
                        "end_x": cur.start_x,
                        "end_y": cur.start_y,
                        "dx": 0,
                        "dy": 0,
                    }
                    new_df = self._create_new_event(window, idx=idx, **kwargs)   
                else:
                    kwargs = {
                        "type_name": "Intervention",
                        "type_id": versa.actiontypes.index("Intervention"),

                        "start_x": cur.start_x,
                        "start_y": cur.start_y,
                        "end_x": cur.start_x,
                        "end_y": cur.start_y,
                        "dx": 0,
                        "dy": 0,
                    }
                    new_df = self._create_new_event(window, idx=idx, **kwargs)
                window = pd.concat(
                    [prev, pd.DataFrame([cur]), new_df, next],
                    axis=0, ignore_index=False, sort=False
                )
                handler_type = "Insert"
            else:
                raise ValueError(f"에러({idx}): {current_state}에서 Tackle이 실패할 경우 조건 없이 self-loop이 발생하기 때문에 "
                                 f"Error Handler가 작동하지 않아야 함.\n{window[PRINT_COLS]}")
        elif current_state == "post_shot":
            return self.check_Pass(current_state, window, idx)
        elif current_state == "kick_off":
            return self.handle_kick_off(window, idx)
        elif current_state == "set_piece":
            return self.remove_event_after_set_piece(current_state, window, idx)
        else:
            raise ValueError(f"에러({idx}): {current_state}에서 Tackle이 발생할 수 없다.\n{window[PRINT_COLS]}")
        
        return window, handler_type

    def check_Intervention(self, current_state, window, idx):
        handler_type = None
        prev, cur, next = self._get_context(window, idx)

        if current_state == "post_shot":
            return self.check_Pass(current_state, window, idx)
        elif current_state == "kick_off":
            return self.handle_kick_off(window, idx)
        elif current_state == "set_piece":
            return self.remove_event_after_set_piece(current_state, window, idx)
        else:
            raise ValueError(f"에러({idx}): {current_state}에서 Intervention이 발생할 수 없다.\n{window[PRINT_COLS]}")

        return window, handler_type
    
    def check_Interception(self, current_state, window, idx):
        handler_type = None
        prev, cur, next = self._get_context(window, idx)

        if current_state == "post_shot":
            return self.check_Pass(current_state, window, idx)
        elif current_state == "kick_off":
            return self.handle_kick_off(window, idx)
        elif current_state == "set_piece":
            return self.remove_event_after_set_piece(current_state, window, idx)
        elif current_state == "ball_neutral":
            # ball_neutral 상태에서 interception이 발생한 경우, recovery로 통일
            cur = cur.copy()
            cur.type_name = "Recovery"
            cur.type_id = versa.actiontypes.index("Recovery")
            window = pd.concat(
                [prev, pd.DataFrame([cur]), next],
                axis=0, ignore_index=False, sort=False
            )
            handler_type = "Modify"
            print(f"\n수정({idx}): {current_state}에서 Interception은 Recovery로 수정됩니다.\n{window[PRINT_COLS]}")
        else:
            raise ValueError(f"에러({idx}): {current_state}에서 Interception이 발생할 수 없다.\n{window[PRINT_COLS]}")

        return window, handler_type
    
    def check_Block(self, current_state, window, idx):
        handler_type = None
        prev, cur, next = self._get_context(window, idx)

        if current_state == "in_possession":
            # Swap: 이전 or 이후 어떤 액션(pass, shot..)을 blocking했는지 추적
            prev_pass_or_shot = prev[prev.type_name.isin(PASS_LIKE + SHOT_LIKE + ["Clearance"])]
            next_pass_or_shot = next[next.type_name.isin(PASS_LIKE + SHOT_LIKE + ["Clearance"])]

            has_prev = not prev_pass_or_shot.empty
            has_next = not next_pass_or_shot.empty

            if has_prev and has_next:
                # Block을 swap할 때는 이전/이후 둘 다 가능성이 존재하므로 시간 차이를 고려하여 swap한다.
                # ex) Clearance(10s) > Recovery(11s) > Block(12s) > Shot(15s)인 경우, Block은 Clearance를 막은 것으로 간주.
                # 즉, Clearance(10s) > Block(12s) > Recovery(12s+1e-3) > Shot(15s)로 swap
                prev_diff_time = abs(prev_pass_or_shot.iloc[-1].time_seconds - cur.time_seconds)
                next_diff_time = abs(next_pass_or_shot.iloc[0].time_seconds - cur.time_seconds)

                if prev_diff_time < next_diff_time:
                    swap_idx = prev_pass_or_shot.iloc[-1].name

                    prev.loc[swap_idx+1:, "time_seconds"] = self._impute_forward_from_current(window, idx) # Block 이후에 발생한 이벤트로 간주하고, 시간 보간
                    window = pd.concat(
                        [prev.loc[:swap_idx], pd.DataFrame([cur]), prev.loc[swap_idx+1:], next], 
                        axis=0, ignore_index=False, sort=False
                    )
                else: 
                    swap_idx = next_pass_or_shot.iloc[0].name

                    next.loc[:swap_idx, "time_seconds"] = self._impute_backward_from_current(window, idx) # Block 이전에 발생한 이벤트로 간주하고, 시간 보간
                    window = pd.concat(
                        [prev, next.loc[:swap_idx], pd.DataFrame([cur]), next.loc[swap_idx+1:]],
                        axis=0, ignore_index=False, sort=False
                    )
            elif not has_prev and has_next:
                swap_idx = next_pass_or_shot.iloc[0].name
                next.loc[:swap_idx, "time_seconds"] = self._impute_backward_from_current(window, idx) # Block 이전에 발생한 이벤트로 간주하고, 시간 보간
                window = pd.concat(
                    [prev, next.loc[:swap_idx], pd.DataFrame([cur]), next.loc[swap_idx+1:]],
                    axis=0, ignore_index=False, sort=False
                )
            elif has_prev and not has_next:
                swap_idx = prev_pass_or_shot.iloc[-1].name
                prev.loc[swap_idx+1:, "time_seconds"] = self._impute_forward_from_current(window, idx) # Block 이후에 발생한 이벤트로 간주하고, 시간 보간
                window = pd.concat(
                    [prev.loc[:swap_idx], pd.DataFrame([cur]), prev.loc[swap_idx+1:], next], 
                    axis=0, ignore_index=False, sort=False
                )
            else:
                print(f"\n보류({idx}): {current_state}에서 Block이 발생한 경우, 이전 또는 이후에 {PASS_LIKE}, {SHOT_LIKE}, [Clearance]가 존재해야 합니다.\n{window[PRINT_COLS]}")
                return window, None
            handler_type = "Swap"
        elif current_state == "kick_off":
            return self.handle_kick_off(window, idx)
        elif current_state == "set_piece":
            return self.remove_event_after_set_piece(current_state, window, idx)
        else:
            raise ValueError(f"에러({idx}): {current_state}에서 {cur.type_name}이 발생할 수 없다.\n{window[PRINT_COLS]}")
        
        return window, handler_type

    def check_Pass_Received(self, current_state, window, idx):
        handler_type = None
        prev, cur, next = self._get_context(window, idx)

        if current_state == "in_transition":
            pass_like = prev[prev["type_name"].isin(PASS_LIKE)]

            if not pass_like.empty and pass_like.iloc[-1].result_name == "Successful":
                # 성공한 패스이면, 그 사이에 어떤 이벤트(block, tackle...)가 끼어있든 received가 있어야한다.
                receive = window[
                    (window["original_event_id"] == pass_like.iloc[-1].relative_id) &
                    (window["type_name"] == "Pass Received")
                ]
                if len(receive) > 1:
                    print(pass_like[PRINT_COLS])
                    print(receive[PRINT_COLS])
                    raise ValueError(f"에러({idx}): {current_state}에서 성공한 패스 이후에 Pass Received 이벤트는 1개여야 한다.\n{window[PRINT_COLS]}")            
                elif len(receive) == 1:
                    received_idx = receive.index[0]

                    if received_idx > idx:
                        # 현재 이벤트 이후에 received 이벤트가 존재하는 경우, received 이벤트를 현재 이벤트 앞으로 이동시킨다.
                        next.at[received_idx, "time_seconds"] = self._impute_closest_previous_time(window, idx)
                        window = pd.concat(
                            [prev, next.loc[[received_idx]], pd.DataFrame([cur]), next.drop(index=received_idx)],
                            axis=0, ignore_index=False, sort=False
                        )
                        handler_type = "Swap"
                        print(f"\n수정({idx}): {current_state}에서 성공한 패스 이후에 존재하는 Pass Received가 현재 Pass 앞으로 이동됩니다.\n{window[PRINT_COLS]}")
                    elif received_idx < idx:
                        # 현재 이벤트 이전에 received 이벤트가 존재하는 경우, 현재 시점과 아무 연관도 없는 이벤트임
                        window = pd.concat(
                            [prev, next],
                            axis=0, ignore_index=False, sort=False
                        )
                        handler_type = "Delete"
                        print(f"\n삭제({idx}): {current_state}에서 아무런 연관도 없는 Pass Received가 발생한다.\n: {window[PRINT_COLS]}")
                else: 
                    # received가 존재하지 않는 경우
                    kwargs = {
                        "original_event_id": f"{pass_like.iloc[-1].original_event_id}_received", # 성공한 패스는 relative_id 기반으로 상태 전이를 검사하므로 임의의 값 부여
                        "time_seconds": self._impute_backward_from_current(window, idx), # Pass Received 이벤트가 발생하기 직전의 시간으로 설정

                        "type_name": "Pass Received",
                        "type_id": versa.actiontypes.index("Pass Received"),
                        
                        "start_x": pass_like.iloc[-1].end_x, 
                        "start_y": pass_like.iloc[-1].end_y,
                        "end_x": pass_like.iloc[-1].end_x,
                        "end_y": pass_like.iloc[-1].end_y,
                        "dx": 0,
                        "dy": 0,
                    }

                    # 주의사항: Pass Received 이벤트를 생성할 경우, 항상 이에 대응되는 Pass 이벤트의 relative_* 정보도 업데이트 필요
                    new_df = self._create_new_event(window, idx=idx,**kwargs) 
                    prev.loc[pass_like.iloc[-1].name, ["relative_player_id", "relative_team_id", "relative_id"]] = new_df[["player_id", "team_id", "original_event_id"]].values[0]
                    window = pd.concat(
                        [prev, new_df, pd.DataFrame([cur]), next],
                        axis=0, ignore_index=False, sort=False
                    )  
                    handler_type = "Insert"
                    print(f"\n생성({idx}): {current_state}에서 성공한 패스 이후에 Pass Received 이벤트가 생성됩니다.\n{window[PRINT_COLS]}")
            else:
                window = pd.concat(
                    [prev, next],
                    axis=0, ignore_index=False, sort=False
                )
                handler_type = "Delete"
                print(f"\n삭제({idx}): {current_state}에서 Pass Received이전에 성공한 패스가 존재하지 않는다.\n{window[PRINT_COLS]}")
        else:
            window = pd.concat(
                [prev, next],
                axis=0, ignore_index=False, sort=False
            )
            handler_type = "Delete"
            print(f"삭제({idx}): {current_state}에서 Pass Received가 발생할 수 없다.\n{window[PRINT_COLS]}")

        return window, handler_type
 
    def check_Recovery(self, current_state, window, idx):
        handler_type = None
        prev, cur, next = self._get_context(window, idx)

        if current_state == "in_possession":
            prev_not_self_loop = prev[~prev['type_name'].isin(SELF_LOOP_LIKE)]

            # TODO: 상대팀이 공을 소유하고 있는 경우, interception or error 구분 필요
            interception_cond = (
                (not prev_not_self_loop.empty) and
                (prev_not_self_loop.iloc[-1].type_name in POSSESSION_LIKE) and
                (prev_not_self_loop.iloc[-1].team_id != cur.team_id) 
            )
            
            error_cond = (
                (not prev_not_self_loop.empty) and
                (prev_not_self_loop.iloc[-1].type_name in POSSESSION_LIKE) and
                (prev_not_self_loop.iloc[-1].team_id == cur.team_id)      
            )

            if interception_cond:
                kwargs = {
                    "type_name": "Interception",
                    "type_id": versa.actiontypes.index("Interception"),

                    "start_x": cur.start_x,
                    "start_y": cur.start_y,
                    "end_x": cur.start_x,
                    "end_y": cur.start_y,
                    "dx": 0,
                    "dy": 0,
                }
                new_df = self._create_new_event(window, idx=idx, **kwargs)   
                window = pd.concat(
                    [prev, new_df, pd.DataFrame([cur]), next],
                    axis=0, ignore_index=False, sort=False
                )
                handler_type = "Insert"
            elif error_cond:
                kwargs = {
                    "time_seconds": self._impute_backward_from_current(window, idx), # Recovery 이벤트가 발생하기 직전의 시간으로 설정

                    "team_id": prev_not_self_loop.iloc[-1].team_id,
                    "player_id": prev_not_self_loop.iloc[-1].player_id,

                    "type_name": "Error",
                    "type_id": versa.actiontypes.index("Error"),

                    "start_x": prev_not_self_loop.iloc[-1].end_x,
                    "start_y": prev_not_self_loop.iloc[-1].end_y,
                    "end_x": prev_not_self_loop.iloc[-1].end_x,
                    "end_y": prev_not_self_loop.iloc[-1].end_y,
                    "dx": 0,
                    "dy": 0,
                }
                new_df = self._create_new_event(window, idx=idx, **kwargs)   
                window = pd.concat(
                    [prev, new_df, pd.DataFrame([cur]), next],
                    axis=0, ignore_index=False, sort=False
                )
                handler_type = "Insert"
            else:
                raise ValueError(f"\보류({idx}): {current_state}에서 Recovery가 발생한 경우, 이전에 SELF_LOOP이 아닌 이벤트가 존재해야한다.\n{window[PRINT_COLS]}")
        elif current_state == "post_shot":
            return self.check_Pass(current_state, window, idx)   
        elif current_state == "set_piece": # foul로 인해 공이 중립상태가 된 이후, recovery가 발생한 경우
            return self.remove_event_after_set_piece(current_state, window, idx)
        elif current_state == "kick_off":
            return self.handle_kick_off(window, idx)
        elif current_state == "in_transition":
            pass_like = prev[prev["type_name"].isin(PASS_LIKE)]

            if not pass_like.empty:
                pass_team_id = pass_like.iloc[-1].team_id
                opponent_team_id = [team_id for team_id in self.team_ids if team_id != pass_team_id][0]
                if cur.team_id == pass_team_id:
                    if pass_like.iloc[-1].result_name == "Successful":
                        receive = window[
                            (window["original_event_id"] == pass_like.iloc[-1].relative_id) &
                            (window["type_name"] == "Pass Received")
                        ]
                        if receive.empty:
                            cur = cur.copy()
                            cur.type_name = "Pass Received"
                            cur.type_id = versa.actiontypes.index("Pass Received")
                            prev.loc[pass_like.iloc[-1].name, ["relative_player_id", "relative_team_id", "relative_id"]] = cur[["player_id", "team_id", "original_event_id"]].values
                            window = pd.concat(
                                [prev, pd.DataFrame([cur]), next],
                                axis=0, ignore_index=False, sort=False
                            )
                            handler_type = "Modify"
                        else:
                            raise ValueError(f"디버깅({idx}): {current_state}에서 Recovery 이전의 Pass Like 이벤트가 성공한 경우, Pass Received 이벤트가 존재해야 함.\n{window[PRINT_COLS]}")
                    else:
                        print(f"디버깅({idx}): {current_state}에서 Recovery 이전의 Pass Like 이벤트가 실패한 경우, 핸들러 로직이 동작하면 안됨.\n{window[PRINT_COLS]}")
                        handler_type = None
                elif cur.team_id == opponent_team_id:
                    cur = cur.copy()
                    cur.type_name = "Interception"
                    cur.type_id = versa.actiontypes.index("Interception")
                    
                    window = pd.concat(
                        [prev, pd.DataFrame([cur]), next],
                        axis=0, ignore_index=False, sort=False
                    )
                    handler_type = "Modify"
                    print(f"\n수정({idx}): {current_state}에서 Recovery 이전의 Pass Like 이벤트의 팀과 다르면 Interception으로 수정됨.\n{window[PRINT_COLS]}")
                else:
                    raise ValueError(f"디버깅({idx}): {current_state}에서 Recovery 이전의 Pass Like 이벤트의 팀과 동일하면 핸들러 로직이 동작하면 안됨.\n{window[PRINT_COLS]}")
            else:
                raise ValueError(f"에러({idx}): {current_state}에서 Recovery 이전에 Pass Like 이벤트가 존재해야 합니다.\n{window[PRINT_COLS]}")
        else:
            raise ValueError(f"에러({idx}): {current_state}에서 Recovery가 발생할 수 없다.\n{window[PRINT_COLS]}")

        return window, handler_type

    def check_Foul(self, current_state, window, idx):
        return window, None

    def check_Error(self, current_state, window, idx):
        handler_type = None
        prev, cur, next = self._get_context(window, idx)

        if current_state == "post_shot":
            return self.check_Pass(current_state, window, idx)
        elif current_state == "set_piece":
            return self.remove_event_after_set_piece(current_state, window, idx)
        else:
            raise ValueError(f"에러({idx}):{current_state}에서 Error가 발생할 수 없다.\n{window[PRINT_COLS]}")
            
        return window, handler_type

    def check_Carry(self, current_state, window, idx):
        handler_type = None
        prev, cur, next = self._get_context(window, idx)

        if current_state in ["in_transition", "ball_neutral", "post_shot"]:
            return self.check_Pass(current_state, window, idx) # Pass가 발생했을 때, 처리하는 handler logic과 동일
        elif current_state == "in_possession":   
            # case1: 이전 possession event와 거리가 3미터 이상 벌어진 경우, Carry 이벤트를 새로 생성
            prev_possession_like = prev[prev['type_name'].isin(POSSESSION_LIKE)]

            cond_add_carry = (
                (not prev_possession_like.empty) and
                ((prev_possession_like.iloc[-1].end_x - cur.start_x)**2 + (prev_possession_like.iloc[-1].end_y - cur.start_y)**2 >= 3**2) and
                (prev_possession_like.iloc[-1].player_id == cur.player_id)
            )
            cond_remove_carry = (cur.end_x - cur.start_x)**2 + (cur.end_y - cur.start_y)**2 < 3**2

            if cond_add_carry:
                # ex) Pass Received -> Carry 간 gap이 3m 이상 벌어진 경우
                kwargs = {
                    "original_event_id": cur.original_event_id,

                    "time_seconds": prev_possession_like.iloc[-1].time_seconds,

                    "type_name": "Carry", 
                    "type_id": versa.actiontypes.index("Carry"),

                    "start_x": prev_possession_like.iloc[-1].start_x, 
                    "start_y": prev_possession_like.iloc[-1].start_y, 
                    "end_x": cur.end_x, # carry의 end_x, end_y를 유지
                    "end_y": cur.end_y,
                    "dx": cur.end_x - prev_possession_like.iloc[-1].start_x,
                    "dy": cur.end_y - prev_possession_like.iloc[-1].start_y,
                }
                new_df = self._create_new_event(window, idx=idx, **kwargs)
                window = pd.concat(
                    [prev, new_df, next], # remove the current 'carry' event. insert new 'carry' event
                    axis=0, ignore_index=False, sort=False
                )
                handler_type = "Insert"
                #print(f"\n생성({idx}): {current_state}에서 Carry의 이동거리가 3미터 이상입니다.\n{window[PRINT_COLS]}")
            elif cond_remove_carry:
                handler_type = "Delete"
                #print(f"\n삭제({idx}): {current_state}에서 Carry의 이동거리가 3미터 미만입니다.\n{window[PRINT_COLS]}")
                window = pd.concat(
                    [prev, next],
                    axis=0, ignore_index=False, sort=False
                )
            else:
                print(f"\보류({idx}): {current_state}에서 Carry가 발생한 경우, 이전에 POSSESSION_LIKE 이벤트가 존재해야한다.\n{window[PRINT_COLS]}")
                handler_type = None
        elif current_state == "set_piece":
            return self.remove_event_after_set_piece(current_state, window, idx)
        elif current_state == "kick_off":
            return self.handle_kick_off(window, idx)
        else:
            raise ValueError(f"에러({idx}):{current_state}에서 Carry가 발생할 수 없다.\n{window[PRINT_COLS]}")
        
        return window, handler_type

    def check_Take_On(self, current_state, window, idx):
        handler_type = None
        if current_state == "kick_off":
            return self.handle_kick_off(window, idx)
        elif current_state == "set_piece":
            return self.remove_event_after_set_piece(current_state, window, idx)
        else:
            return self.check_Pass(current_state, window, idx)

        return window, handler_type
    
    def check_Shot(self, current_state, window, idx):
        handler_type = None
        prev, cur, next = self._get_context(window, idx)

        if current_state in ["in_transition", "ball_neutral", "in_possession"]:
            return self.check_Pass(current_state, window, idx)
        elif current_state == "post_shot": # 생성: post_shot상태에서 슛이 또 발생한 경우, 누군가 공을 잡은 경우
            kwargs = {
                "type_name": "Recovery",
                "type_id": versa.actiontypes.index("Recovery"),

                "start_x": cur.start_x,
                "start_y": cur.start_y,
                "end_x": cur.start_x,  
                "end_y": cur.start_y,
                "dx": 0,
                "dy": 0,
            }
            new_df = self._create_new_event(window, idx=idx, **kwargs)

            window = pd.concat(
                [prev, new_df, pd.DataFrame([cur]), next],
                axis=0, ignore_index=False, sort=False
            )
            handler_type = "Insert"
        elif current_state == "kick_off":
            return self.handle_kick_off(window, idx)
        elif current_state == "set_piece":
            return self.remove_event_after_set_piece(current_state, window, idx)
        else:
            raise ValueError(f"에러({idx}):{current_state}에서 Shot이 발생할 수 없다.\n{window[PRINT_COLS]}")
        
        return window, handler_type

    def check_Clearance(self, current_state, window, idx):
        handler_type = None
        if current_state == "kick_off":
            return self.handle_kick_off(window, idx)
        elif current_state == "set_piece":
            return self.remove_event_after_set_piece(current_state, window, idx)
        elif current_state in ["in_transition", "ball_neutral", "in_possession", "post_shot"]:
            return self.check_Pass(current_state, window, idx)

        return window, handler_type
    
    def check_Deflection(self, current_state, window, idx):
        '''
        Deflection: When a shot hits an outfield player's body and changes direction
        handler: Shot과의 스트림 문제를 해결하기 위해, Shot 이전에 발생한 Deflection을 처리한다.
        '''
        return self.check_Block(current_state, window, idx)

    def check_Offside(self, current_state, window, idx):
        return window, None

    def check_Pass(self, current_state, window, idx):
        handler_type = None
        prev, cur, next = self._get_context(window, idx)

        if current_state == "in_transition":
            """
                이전 이벤트에 성공한 패스가 있다면, 무조건 received 이벤트가 발생해야하는 것이므로 중간에 tackle, block이 껴있든 말든 received 이벤트를 생성한다.
                이전 이벤트에 실패한 패스가 있다면, 
            """
            pass_like = prev[prev["type_name"].isin(PASS_LIKE)]

            if not pass_like.empty and pass_like.iloc[-1].result_name == "Successful":  
                # 성공한 패스이면, 그 사이에 어떤 이벤트(block, tackle...)가 끼어있든 received가 있어야한다.
                receive = window[
                    (window["original_event_id"] == pass_like.iloc[-1].relative_id) &
                    (window["type_name"] == "Pass Received")
                ]
                if len(receive) > 1:
                    raise ValueError(f"에러({idx}): {current_state}에서 성공한 패스 이후에 Pass Received 이벤트는 1개여야 한다.\n{window[PRINT_COLS]}")            
                elif len(receive) == 1:
                    received_idx = receive.index[0]

                    if received_idx > idx:
                        # 현재 이벤트 이후에 received 이벤트가 존재하는 경우, received 이벤트를 현재 이벤트 앞으로 이동시킨다.
                        next.at[received_idx, "time_seconds"] = self._impute_closest_previous_time(window, idx)
                        window = pd.concat(
                            [prev, next.loc[[received_idx]], pd.DataFrame([cur]), next.drop(index=received_idx)],
                            axis=0, ignore_index=False, sort=False
                        )
                        handler_type = "Swap"
                        print(f"\n수정({idx}): {current_state}에서 성공한 패스 이후에 존재하는 Pass Received가 현재 Pass 앞으로 이동됩니다.\n{window[PRINT_COLS]}")
                    elif received_idx < idx:
                        # 현재 이벤트 이전에 received 이벤트가 존재하는 경우
                        if pass_like.iloc[-1].team_id == cur.team_id: 
                            # 성공한 패스이므로 passer과 receiver의 팀이 동일해야 한다.
                            kwargs = {
                                "original_event_id": f"{pass_like.iloc[-1].original_event_id}_received", # 성공한 패스는 relative_id 기반으로 상태 전이를 검사하므로 임의의 값 부여
                                "time_seconds": self._impute_backward_from_current(window, idx), # Pass Received 이벤트가 발생하기 직전의 시간으로 설정

                                "type_name": "Pass Received",
                                "type_id": versa.actiontypes.index("Pass Received"),
                                
                                "start_x": pass_like.iloc[-1].end_x, 
                                "start_y": pass_like.iloc[-1].end_y,
                                "end_x": pass_like.iloc[-1].end_x,
                                "end_y": pass_like.iloc[-1].end_y,
                                "dx": 0,
                                "dy": 0,
                            }

                            # 주의사항: Pass Received 이벤트를 생성할 경우, 항상 이에 대응되는 Pass 이벤트의 relative_* 정보도 업데이트 필요
                            new_df = self._create_new_event(window, idx=idx,**kwargs) 
                            prev.loc[pass_like.iloc[-1].name, ["relative_player_id", "relative_team_id", "relative_id"]] = new_df[["player_id", "team_id", "original_event_id"]].values[0]
                            window = pd.concat(
                                [prev, new_df, pd.DataFrame([cur]), next],
                                axis=0, ignore_index=False, sort=False
                            )  
                            handler_type = "Insert"
                            print(f"\n생성({idx}): {current_state}에서 성공한 패스 이후에 Pass Received 이벤트가 생성됩니다.\n{window[PRINT_COLS]}")
                        else:
                            raise ValueError(f"에러({idx}): {current_state}에서 성공한 패스 이후에 존재하는 Pass Received의 팀이 성공한 패스의 팀과 다르다.\n{window[PRINT_COLS]}")
                    else:
                        raise ValueError(f"에러({idx}): {current_state}에서 성공한 패스 이후에 Pass Received 이벤트의 인덱스가 현재 인덱스와 동일할 수 없다.\n{window[PRINT_COLS]}")
                else: 
                    # received가 존재하지 않는 경우
                    kwargs = {
                        "original_event_id": f"{pass_like.iloc[-1].original_event_id}_received", # 성공한 패스는 relative_id 기반으로 상태 전이를 검사하므로 임의의 값 부여
                        "time_seconds": self._impute_backward_from_current(window, idx), # Pass Received 이벤트가 발생하기 직전의 시간으로 설정

                        "type_name": "Pass Received",
                        "type_id": versa.actiontypes.index("Pass Received"),
                        
                        "start_x": pass_like.iloc[-1].end_x, 
                        "start_y": pass_like.iloc[-1].end_y,
                        "end_x": pass_like.iloc[-1].end_x,
                        "end_y": pass_like.iloc[-1].end_y,
                        "dx": 0,
                        "dy": 0,
                    }

                    # 주의사항: Pass Received 이벤트를 생성할 경우, 항상 이에 대응되는 Pass 이벤트의 relative_* 정보도 업데이트 필요
                    new_df = self._create_new_event(window, idx=idx,**kwargs) 
                    prev.loc[pass_like.iloc[-1].name, ["relative_player_id", "relative_team_id", "relative_id"]] = new_df[["player_id", "team_id", "original_event_id"]].values[0]
                    window = pd.concat(
                        [prev, new_df, pd.DataFrame([cur]), next],
                        axis=0, ignore_index=False, sort=False
                    )  
                    handler_type = "Insert"
                    print(f"\n생성({idx}): {current_state}에서 성공한 패스 이후에 Pass Received 이벤트가 생성됩니다.\n{window[PRINT_COLS]}")
            elif not pass_like.empty and pass_like.result_name.iloc[-1] == "Unsuccessful": 
                # 실패한 패스이후 상대팀이 공을 소유한 경우, interception or recovery 이벤트를 생성한다.
                # 주의 사항: 실패한 pass_like과 현재 이벤트(Pass) 사이에 다른 이벤트가 존재해도 팀이 다르면 interception
                # ex1) 실패한 Pass(A팀) -> Pass(B팀)의 경우, 실패한 Pass(A팀) -> interception(B팀) -> Pass(B팀)
                # ex2) 실패한 Pass(A팀) -> block(B) -> Pass(B팀)의 경우, 실패한 Pass(A팀) -> block(B) -> interception(B팀) -> Pass(B팀)
                pass_team_id = pass_like.iloc[-1].team_id
                opponet_team_id = [team_id for team_id in self.team_ids if team_id != pass_team_id][0]
                
                if cur.team_id == pass_team_id:
                    kwargs = {
                        "type_name": "Recovery",
                        "type_id": versa.actiontypes.index("Recovery"),
                        
                        "start_x": cur.start_x,
                        "start_y": cur.start_y,
                        "end_x": cur.start_x, 
                        "end_y": cur.start_y,
                        "dx": 0,
                        "dy": 0,
                    }
                elif cur.team_id == opponet_team_id:
                    kwargs = {
                        "type_name": "Interception",
                        "type_id": versa.actiontypes.index("Interception"),

                        "start_x": cur.start_x,
                        "start_y": cur.start_y,
                        "end_x": cur.start_x,
                        "end_y": cur.start_y,
                        "dx": 0,
                        "dy": 0,
                    }
                else:
                    # pass_like의 팀 정보가 결측치인 경우, pass_like 이전 공을 소유한 이벤트를 추적하여 recovery or interception 구분
                    prev_possession_like = prev[
                        (prev['type_name'].isin(POSSESSION_LIKE)) &
                        (prev.index < pass_like.iloc[-1].name) # pass_like 이전 이벤트만 고려
                    ]
                    if not prev_possession_like.empty and prev_possession_like.iloc[-1].team_id == cur.team_id:
                        kwargs = {
                            "type_name": "Recovery",
                            "type_id": versa.actiontypes.index("Recovery"),
                            
                            "start_x": cur.start_x,
                            "start_y": cur.start_y,
                            "end_x": cur.start_x, 
                            "end_y": cur.start_y,
                            "dx": 0,
                            "dy": 0,
                        }
                    elif not prev_possession_like.empty and prev_possession_like.iloc[-1].team_id == opponet_team_id:
                        kwargs = {
                            "type_name": "Interception",
                            "type_id": versa.actiontypes.index("Interception"),

                            "start_x": cur.start_x,
                            "start_y": cur.start_y,
                            "end_x": cur.start_x,
                            "end_y": cur.start_y,
                            "dx": 0,
                            "dy": 0,
                        }
                    else:
                        raise ValueError(f"에러({idx}): {current_state}에서 Recovery or Interception 구분 불가. \
                                        pass_like 팀 ID: {pass_team_id}, 현재 이벤트 팀 ID: {cur.team_id}, opponet 팀 ID: {opponet_team_id} \
                                        \n{window[PRINT_COLS]}")
                
                new_df = self._create_new_event(window, idx=idx,**kwargs)
                window = pd.concat(
                    [prev, new_df, pd.DataFrame([cur]), next],
                    axis=0, ignore_index=False, sort=False
                )
                handler_type = "Insert"
            else:
                if not pass_like.empty:
                    # 패스의 결과가 명확하지 않은 경우, pass_like의 팀과 현재 이벤트의 팀을 비교하여 recovery or interception 생성
                    pass_team_id = pass_like.iloc[-1].team_id
                    opponet_team_id = [team_id for team_id in self.team_ids if team_id != pass_team_id][0]
                    
                    if cur.team_id == pass_team_id:
                        kwargs = {
                            "type_name": "Recovery",
                            "type_id": versa.actiontypes.index("Recovery"),
                            
                            "start_x": cur.start_x,
                            "start_y": cur.start_y,
                            "end_x": cur.start_x, 
                            "end_y": cur.start_y,
                            "dx": 0,
                            "dy": 0,
                        }
                    elif cur.team_id == opponet_team_id:
                        kwargs = {
                            "type_name": "Interception",
                            "type_id": versa.actiontypes.index("Interception"),

                            "start_x": cur.start_x,
                            "start_y": cur.start_y,
                            "end_x": cur.start_x,
                            "end_y": cur.start_y,
                            "dx": 0,
                            "dy": 0,
                        }
                    else:
                        # pass_like의 팀 정보가 결측치인 경우, pass_like 이전 공을 소유한 이벤트를 추적하여 recovery or interception 구분
                        prev_possession_like = prev[
                            (prev['type_name'].isin(POSSESSION_LIKE)) &
                            (prev.index < pass_like.iloc[-1].name) # pass_like 이전 이벤트만 고려
                        ]
                        if not prev_possession_like.empty and prev_possession_like.iloc[-1].team_id == cur.team_id:
                            kwargs = {
                                "type_name": "Recovery",
                                "type_id": versa.actiontypes.index("Recovery"),
                                
                                "start_x": cur.start_x,
                                "start_y": cur.start_y,
                                "end_x": cur.start_x, 
                                "end_y": cur.start_y,
                                "dx": 0,
                                "dy": 0,
                            }
                        elif not prev_possession_like.empty and prev_possession_like.iloc[-1].team_id == opponet_team_id:
                            kwargs = {
                                "type_name": "Interception",
                                "type_id": versa.actiontypes.index("Interception"),

                                "start_x": cur.start_x,
                                "start_y": cur.start_y,
                                "end_x": cur.start_x,
                                "end_y": cur.start_y,
                                "dx": 0,
                                "dy": 0,
                            }
                        else:
                            raise ValueError(f"에러({idx}): {current_state}에서 Recovery or Interception 구분 불가. \
                                            pass_like 팀 ID: {pass_team_id}, 현재 이벤트 팀 ID: {cur.team_id}, opponet 팀 ID: {opponet_team_id} \
                                            \n{window[PRINT_COLS]}")
                    
                    new_df = self._create_new_event(window, idx=idx,**kwargs)
                    window = pd.concat(
                        [prev, new_df, pd.DataFrame([cur]), next],
                        axis=0, ignore_index=False, sort=False
                    )
                    handler_type = "Insert"
                else:
                    raise ValueError(f"에러({idx}): {current_state}에서 Pass 이전에 반드시 Pass Like 이벤트가 존재해야 합니다.\n{window[PRINT_COLS]}")
        elif current_state == "ball_neutral":
            kwargs = {
                "type_name": "Recovery",
                "type_id": versa.actiontypes.index("Recovery"),

                "start_x": cur.start_x,
                "start_y": cur.start_y,
                "end_x": cur.start_x,  
                "end_y": cur.start_y,
                "dx": 0,
                "dy": 0,
            }
            new_df = self._create_new_event(window, idx=idx, **kwargs)   

            window = pd.concat(
                [prev, new_df, pd.DataFrame([cur]), next],
                axis=0, ignore_index=False, sort=False
            )
            handler_type = "Insert"
        elif current_state == "post_shot": 
            # shot의 결과 정보를 바탕으로 block, goal post, goal miss 이벤트 생성
            shot = prev[prev["type_name"].isin(SHOT_LIKE)]

            if not shot.empty and shot.iloc[-1].result_name == "Blocked":   
                kwargs = {
                    "time_seconds": self._impute_closest_previous_time(window, idx),

                    "team_id": [team_id for team_id in self.team_ids if team_id != shot.iloc[-1].team_id][0],
                    "player_id": np.nan,

                    "type_name": "Block",
                    "type_id": versa.actiontypes.index("Block"),

                    "start_x": shot.iloc[-1].end_x,
                    "start_y": shot.iloc[-1].end_y,
                    "end_x": shot.iloc[-1].end_x,
                    "end_y": shot.iloc[-1].end_y,
                    "dx": 0,
                    "dy": 0,
                }
                new_df = self._create_new_event(window, idx=idx, **kwargs)   
                handler_type = "Insert"
            elif not shot.empty and shot.iloc[-1].result_name == "On Target":
                # On Target 슛이 발생한 경우, 상대팀의 특정 선수에 의해 stop된 경우이므로 block 이벤트 생성      
                kwargs = {
                    "time_seconds": self._impute_closest_previous_time(window, idx),

                    "team_id": [team_id for team_id in self.team_ids if team_id != shot.iloc[-1].team_id][0],
                    "player_id": np.nan,

                    "type_name": "Block",
                    "type_id": versa.actiontypes.index("Block"),

                    "start_x": shot.iloc[-1].end_x,
                    "start_y": shot.iloc[-1].end_y,
                    "end_x": shot.iloc[-1].end_x,
                    "end_y": shot.iloc[-1].end_y,
                    "dx": 0,
                    "dy": 0,
                }
                new_df = self._create_new_event(window, idx=idx, **kwargs)     
                handler_type = "Insert"
            elif not shot.empty and shot.iloc[-1].result_name == "Off Target":
                kwargs = {
                    "time_seconds": self._impute_closest_previous_time(window, idx),

                    "team_id": shot.iloc[-1].team_id,
                    "player_id": shot.iloc[-1].player_id,

                    "type_name": "Goal Post",
                    "type_id": versa.actiontypes.index("Goal Post"),

                    "start_x": shot.iloc[-1].end_x,
                    "start_y": shot.iloc[-1].end_y,
                    "end_x": shot.iloc[-1].end_x,
                    "end_y": shot.iloc[-1].end_y,
                    "dx": 0,
                    "dy": 0,
                }
                new_df = self._create_new_event(window, idx=idx, **kwargs)
                handler_type = "Insert"
            elif not shot.empty and shot.iloc[-1].result_name == "Low Quality Shot":
                kwargs = {
                    "time_seconds": self._impute_closest_previous_time(window, idx),

                    "team_id": shot.iloc[-1].team_id,
                    "player_id": shot.iloc[-1].player_id,

                    "type_name": "Goal Miss",
                    "type_id": versa.actiontypes.index("Goal Miss"),

                    "start_x": shot.iloc[-1].end_x,
                    "start_y": shot.iloc[-1].end_y,
                    "end_x": shot.iloc[-1].end_x,
                    "end_y": shot.iloc[-1].end_y,
                    "dx": 0,
                    "dy": 0,
                }
                new_df = self._create_new_event(window, idx=idx, **kwargs)
                handler_type = "Insert"
            else:
                return window, handler_type

            window = pd.concat(
                [prev, new_df, pd.DataFrame([cur]), next], 
                axis=0, ignore_index=False, sort=False
            )   
        elif current_state == "in_possession":
            prev_possession_like = prev[prev['type_name'].isin(POSSESSION_LIKE)]
            prev_possession_like = prev_possession_like.iloc[-1]
            
            
            far_enough = (prev_possession_like.end_x - cur.start_x)**2 + (prev_possession_like.end_y - cur.start_y)**2 >= 3**2
            same_player = prev_possession_like.player_id == cur.player_id

            if same_player and far_enough:
                # ex) Pass Received -> Pass 간 gap이 3m 이내로 벌어진 경우
                kwargs = {
                    "time_seconds": prev_possession_like.time_seconds,

                    "type_name": "Carry", # carry event 생성
                    "type_id": versa.actiontypes.index("Carry"),

                    "start_x": prev_possession_like.start_x, 
                    "start_y": prev_possession_like.start_y,
                    "end_x": cur.start_x,
                    "end_y": cur.start_y,
                    "dx": cur.start_x - prev_possession_like.start_x,
                    "dy": cur.start_y - prev_possession_like.start_y,
                }
                new_df = self._create_new_event(window, idx=idx, **kwargs)
                window = pd.concat(
                    [prev, new_df, pd.DataFrame([cur]), next],
                    axis=0, ignore_index=False, sort=False
                )
                handler_type = "Insert"
        elif current_state == "set_piece":
            return self.remove_event_after_set_piece(current_state, window, idx)
        else:
            raise ValueError(f"에러({idx}):{current_state}에서 Pass가 발생할 수 없다.\n{window[PRINT_COLS]}")
        
        return window, handler_type

    def check_Cross(self, current_state, window, idx):
        handler_type = None
        if current_state == "kick_off":
            return self.handle_kick_off(window, idx)
        else:
            return self.check_Pass(current_state, window, idx)
        
        return window, handler_type
    
    def remove_event_after_set_piece(self, current_state, window, idx):
        handler_type = None
        prev, cur, next = self._get_context(window, idx)

        # case1: 세트피스 관련 이벤트가 존재하지 않는 경우, 세트피스를 생성
        # ex) foul -> shot. 방송에 포착되지 않는 경우, 종종 세트피스가 생략되는 경우가 존재
        set_piece_like = next[
            (next["type_name"].isin(SETPIECE_LIKE)) &
            (next["time_seconds"] - cur.time_seconds <= MARGIN_TIME_SECONDS)
        ]

        # case2: 경기가 중단된 경우, Recovery를 생성
        # ex) pass received -> pause -> pass. 경기 중단 이후, 세트피스가 아닌 일반 패스가 발생하는 경우
        pause_like = prev[
            (prev["type_name"].isin(PAUSE_LIKE)) &
            (prev["type_name"] != "Foul")
        ]
        
        if set_piece_like.empty:
            opposite_team_id = [team_id for team_id in self.team_ids if team_id != cur.team_id][0]  
            kwargs = {
                "original_event_id": f"{cur.original_event_id}_setpiece",
                
                "team_id": opposite_team_id,
                "player_id": np.nan,

                "type_name": "Pass_Freekick",
                "type_id": versa.actiontypes.index("Pass_Freekick"),

                "start_x": cur.start_x,
                "start_y": cur.start_y,
                "end_x": next.iloc[0].start_x if not next.empty else cur.start_x,
                "end_y": next.iloc[0].start_y if not next.empty else cur.start_y,
                "dx": next.iloc[0].start_x - cur.start_x if not next.empty else 0,
                "dy": next.iloc[0].start_y - cur.start_y if not next.empty else 0,
            }
            new_df = self._create_new_event(window, idx=idx, **kwargs)
            window = pd.concat(
                [prev, new_df, pd.DataFrame([cur]), next],
                axis=0, ignore_index=False, sort=False
            )
            handler_type = "Insert"
        elif (not pause_like.empty) and (cur.type_name in ON_BALL_LIKE):
            # pause 이후에 on-ball 이벤트가 발생한 경우, recovery 이벤트 생성
            kwargs = {
                "time_seconds": self._impute_backward_from_current(window, idx), # recovery 이벤트가 발생하기 직전의 시간으로 설정

                "team_id": cur.team_id,
                "player_id": cur.player_id,

                "type_name": "Recovery",
                "type_id": versa.actiontypes.index("Recovery"),

                "start_x": cur.start_x,
                "start_y": cur.start_y,
                "end_x": cur.start_x,
                "end_y": cur.start_y,
                "dx": 0,
                "dy": 0,
            }
            new_df = self._create_new_event(window, idx=idx, **kwargs)
            window = pd.concat(
                [prev, new_df, pd.DataFrame([cur]), next],
                axis=0, ignore_index=False, sort=False
            )
            handler_type = "Insert"
            print(f"\n생성({idx}): {current_state}에서 Pause 이후 on-ball이 진행되므로 Recovery 이벤트를 생성한다.\n{window[PRINT_COLS]}")
        else:
            window = pd.concat(
                [prev, next],
                axis=0, ignore_index=False, sort=False
            )
            handler_type = "Delete"
            print(f"\n삭제({idx}): {current_state}에서 {cur.type_name}가 발생할 수 없다.\n{window[PRINT_COLS]}")

        return window, handler_type
    
    def handle_kick_off(self, window, idx):
        handler_type = None
        prev, cur, next = self._get_context(window, idx)

        # find kick-off team
        if "Goal" in prev["type_name"].values:
            goal = prev[prev["type_name"] == "Goal"].iloc[-1]
            kick_off_team_id = [team_id for team_id in self.team_ids if team_id != goal.team_id][0] # 득점팀이 아닌 팀이 킥오프
        elif "Own Goal" in prev["type_name"].values:
            owngoal = prev[prev["type_name"] == "Own Goal"].iloc[-1]
            kick_off_team_id = [team_id for team_id in self.team_ids if team_id == owngoal.team_id][0] # 자책골 팀이 킥오프
        else:
            print(f"\n에러({idx}): kick-off 이전에 Goal or Own Goal이 존재해야 합니다.\n{window[PRINT_COLS]}")
            return window, handler_type

        next_pass_or_shot = next[next['type_name'].isin(["Pass", "Shot"])] # kick-off 상태에서 발생할 수 있는 액션은 Pass or Shot
        has_kick_off = (
                not next_pass_or_shot.empty and 
                (abs(next_pass_or_shot.iloc[0].start_x - versa.config.field_length // 2) < KICK_OFF_CIRCLE_RADIUS) and # 중앙에서 시작한 패스가 존재하는지
                (abs(next_pass_or_shot.iloc[0].start_y - versa.config.field_width // 2) < KICK_OFF_CIRCLE_RADIUS)      # 중앙에서 시작한 패스가 존재하는지
        )
        if not has_kick_off:
            kwargs = {
                "time_seconds": self._impute_backward_from_current(window, idx), # kick-off 이전에 가까운 시간으로 보간

                "team_id": kick_off_team_id,
                "player_id": np.nan,

                "type_name": "Pass",
                "type_id": versa.actiontypes.index("Pass"),
                "result_name": "Successful",  # kick-off 패스는 항상 성공으로 간주

                "start_x": versa.config.field_length // 2,
                "start_y": versa.config.field_width // 2,
                "end_x": next.iloc[0].start_x if not next.empty else np.nan,
                "end_y": next.iloc[0].start_y if not next.empty else np.nan,
                "dx": next.iloc[0].start_x - versa.config.field_length // 2 if not next.empty else np.nan,
                "dy": next.iloc[0].start_y - versa.config.field_width // 2 if not next.empty else np.nan,
            }
            new_df = self._create_new_event(window, idx=idx, **kwargs)
            window = pd.concat(
                [prev, new_df, pd.DataFrame([cur]), next],
                axis=0, ignore_index=False, sort=False
            )
            handler_type = "Insert"
            print(f"\n생성{idx}: kick-off 상태에서 Kick-off Pass 이벤트 존재하지 않으므로 Pass 이벤트 생성한다.\n{window[PRINT_COLS]}")

        return window, handler_type