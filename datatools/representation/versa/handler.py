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
    
    DELETE,
    INSERT,
    MODIFY,
    SWAP
)
# Define Transition Conditions
class ErrorHandler:
    """
    ErrorHandler 클래스는 VERSA 표현에서 발생할 수 있는 이벤트 시퀀스의 불일치나 논리적 오류를 감지하고 수정하는 역할을 담당합니다.
    valid_pred, cur, valid_next 정보를 활용하여 이전 이벤트와 이후 이벤트를 고려하여 현재 이벤트의 유효성을 판단하고, 필요에 따라 이벤트를 삽입, 삭제, 수정 또는 교체하는 방식으로 오류를 처리합니다.
    단, Delete 과정의 데이터셋은 핸들링 과정에서 제외된 상태로 남게 되므로, 검증만 valid_pred, cur, valid_next 정보로 활용하고, 수정된 데이터로 업데이트할 때는 prev, cur, next 정보를 활용하여 업데이트하는 방식으로 구현됩니다.
    """
    
    def __init__(self):
        self.GAP_THRESHOLD = 5 # 3 meters
        self.team_ids = []
        self.player_ids = []
    
    def set_teams(self, teams):
        self.team_ids = teams
    def set_players(self, players):
        self.player_ids = players

    def _get_context(self, window, idx):
        try:
            raw_prev = window.loc[:idx-1] # 이전 이벤트
            valid_prev = window[window["handler_type"] != DELETE].loc[:idx-1]
        except:
            print(f"Empty previous events\n{window[PRINT_COLS]}")
            raw_prev = pd.DataFrame()
            valid_prev = pd.DataFrame()
        cur = window.loc[idx]     # 현재 이벤트(현재 state에서 발생할 수 없는 이벤트)

        try:
            raw_next = window.loc[idx+1:] # 이벤트 시퀀스 검증을 위함
            valid_next = window[window["handler_type"] != DELETE].loc[idx+1:]
        except:
            print(f"Empty next events\n{window[PRINT_COLS]}")
            raw_next = pd.DataFrame()
            valid_next = pd.DataFrame()

        return raw_prev, valid_prev, cur, raw_next, valid_next
        #return raw_prev, cur, raw_next

    def _modify_event(self, event, **kwargs):
        modified_event = event.copy()
        
        for key, value in kwargs.items():
            modified_event[key] = value
        return pd.DataFrame([modified_event])
    
    def _create_new_event(self, window, idx, **kwargs):
        _, _, cur, _, _ = self._get_context(window, idx)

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

            "relative_event_id": np.nan,
            "relative_team_id": np.nan,
            "relative_player_id": np.nan,
            
            "type_name": cur.type_name,
            "type_id": versa.actiontypes.index(cur.type_name),
            "result_name": cur.result_name,
            "result_id": versa.results.index(cur.result_name),

            "start_x": cur.start_x,
            "start_y": cur.start_y,
            "end_x": cur.end_x,
            "end_y": cur.end_y,
            
            "handler_type": None, # Insert, Delete, Modify, Swap
        }

        # Update event values with updated event information (kwargs)
        for key, value in kwargs.items():
            new_event[key] = value

        return pd.DataFrame([new_event])

    def _impute_closest_previous_time(self, window, idx):
        """이전 이벤트 시점에 가깝게 time_seconds 보간."""
        _, valid_prev, cur, _, _ = self._get_context(window, idx)
        
        if valid_prev.empty:
            return cur.time_seconds
        else:
            return min(valid_prev.iloc[-1].time_seconds + MARGIN_TIME_SECONDS, (valid_prev.iloc[-1].time_seconds + cur.time_seconds) / 2)

    def _impute_closest_next_time(self, window, idx):
        """다음 이벤트 시점에 가깝게 time_seconds 보간."""
        _, _, cur, _, valid_next = self._get_context(window, idx)
        
        if valid_next.empty:
            return cur.time_seconds
        else:
            return max(valid_next.iloc[0].time_seconds - MARGIN_TIME_SECONDS, (cur.time_seconds + valid_next.iloc[0].time_seconds) / 2)

    def _impute_backward_from_current(self, window, idx):
        """현재 이벤트 시점에서 이전 방향으로 time_seconds 보간."""
        _, valid_prev, cur, _, _ = self._get_context(window, idx)
        
        if valid_prev.empty:
            return cur.time_seconds
        else:
            return max(cur.time_seconds - MARGIN_TIME_SECONDS, (valid_prev.iloc[-1].time_seconds + cur.time_seconds) / 2)
        
    def _impute_forward_from_current(self, window, idx):
        """현재 이벤트 시점에서 이후 방향으로 time_seconds 보간."""
        _, _, cur, _, valid_next = self._get_context(window, idx)
        
        if valid_next.empty:
            return cur.time_seconds
        else:
            return min(cur.time_seconds + MARGIN_TIME_SECONDS, (cur.time_seconds + valid_next.iloc[0].time_seconds) / 2)

    
    def _impute_out_event(self, window, idx):
        """
            세트피스 이전에 발생하는 가상의 'Out' 이벤트 정보(위치, 시간)를 보간.
            세트피스 이전에 발생한 이벤트(e.g, block, deflection)가 명확한 end_location 를 갖지 않는 경우, 'Out' 이벤트를 생성하여 데이터의 연속성을 확보.

            - 위치 보간: 이전 이벤트의 끝 위치가 없는 경우, x좌표는 세트피스가 발생한 측면을 기준으로 보간. y좌표는 이전 이벤트의 시작 y좌표로 보간
            - 시간 보간: 이전 이벤트의 끝 시간이 없는 경우, 이전 이벤트 발생 시간과 근접한 시간으로 보간. 단, 세트피스가 발생한 시간은 넘지 않도록 조정.

            Returns:
                tuple[float, float, float]: 보간된 'Out' 이벤트의 x좌표, y좌표, 시간(초).
        """

        _, valid_prev, cur, _, _ = self._get_context(window, idx)
        valid_prev = valid_prev[~valid_prev["type_name"].isin(SELF_LOOP_LIKE)].iloc[-1] # self-loop 이벤트 제외하고 이전 이벤트 고려

        team_id, player_id = valid_prev.team_id, valid_prev.player_id

        if valid_prev.type_name in EXIST_END_LOC_LIKE:
            out_start_x, out_start_y = valid_prev.end_x, valid_prev.end_y
        else:
            out_start_x = 0 if cur.start_x < versa.config.field_length / 2 else versa.config.field_length # 세트피스가 발생한 측면을 기준으로 x좌표 보간
            out_start_y = valid_prev.start_y

        if pd.isna(valid_prev.relative_time_seconds):
            out_time = self._impute_closest_previous_time(window, idx)
        else:
            out_time = valid_prev.relative_time_seconds
        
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
        raw_prev, _, cur, raw_next, _ = self._get_context(window, idx)
        
        if current_state in ["in_transition", "in_possession", "ball_neutral", "post_shot"]:
            handler_type = INSERT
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
                
                "handler_type": handler_type,
            }
            new_df = self._create_new_event(window, idx=idx, **kwargs)

            window = pd.concat(
                [raw_prev, new_df, pd.DataFrame([cur]), raw_next], 
                axis=0, ignore_index=False, sort=False
            )
        elif current_state == "kick_off":
            return self.handle_kick_off(window, idx)
        else:
            return window, handler_type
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
        raw_prev, _, cur, raw_next, _ = self._get_context(window, idx)

        if current_state in ["in_transition", "in_possession", "ball_neutral", "post_shot"]:
            handler_type = INSERT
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
                
                "handler_type": handler_type,
            }
            new_df = self._create_new_event(window, idx=idx, **kwargs)     

            window = pd.concat(
                [raw_prev, new_df, pd.DataFrame([cur]), raw_next], 
                axis=0, ignore_index=False, sort=False
            )
            
        elif current_state == "kick_off":
            return self.handle_kick_off(window, idx)
        else:
            return window, handler_type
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

    def check_Goal_Miss(self, current_state, window, idx):
        return window, None
    
    def check_Tackle(self, current_state, window, idx):
        handler_type = None
        raw_prev, valid_prev, cur, raw_next, valid_next = self._get_context(window, idx)
        
        on_the_ball_after_tackle = valid_next[valid_next['type_name'].isin(ON_BALL_LIKE)]
        prev_possession_like = valid_prev[valid_prev["type_name"].isin(POSSESSION_LIKE + ON_BALL_LIKE)]
        
        if current_state == "in_transition":
            if cur.result_name == "Successful": # 성공한 태클의 경우, Interception or Intervention
                # interception_cond: 공을 명확하게 회수한 후, on_ball 액션을 이어간 경우만, 인터셉션으로 간주. 
                # on_ball 액션없이 바로 뺏긴 경우도 Interception이 가능하지만, 문제는 바로 뺏긴 경우 이를 구분할 수 있는 수단이 없음
                # 따라서 versa에서는 명확한 온 볼 액션의 유무로 인터셉션 여부를 판단
                handler_type = INSERT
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
                        "handler_type": handler_type,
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
                        "handler_type": handler_type,
                    }
                    new_df = self._create_new_event(window, idx=idx, **kwargs)
                window = pd.concat(
                    [raw_prev, pd.DataFrame([cur]), new_df, raw_next],
                    axis=0, ignore_index=False, sort=False
                ) 
            else:
                return window, handler_type
                raise ValueError(f"에러({idx}): {current_state}에서 Tackle이 실패할 경우 조건 없이 self-loop이 발생하기 때문에 "
                                 f"Error Handler가 작동하지 않아야 함.\n{window[PRINT_COLS]}")
        elif current_state == "in_possession":
            gap = (prev_possession_like.iloc[-1].end_x - cur.start_x)**2 + (prev_possession_like.iloc[-1].end_y - cur.start_y)**2
            within_3m = (
                (not prev_possession_like.empty) and 
                (gap < self.GAP_THRESHOLD**2)
            )
            if not within_3m:
                handler_type = MODIFY
                
                kwargs = {
                    "start_x": prev_possession_like.iloc[-1].end_x,
                    "start_y": prev_possession_like.iloc[-1].end_y,
                    "end_x": prev_possession_like.iloc[-1].end_x,
                    "end_y": prev_possession_like.iloc[-1].end_y,
                    "handler_type": handler_type,
                }
                cur = self._modify_event(cur, **kwargs)

                window = pd.concat(
                    [raw_prev, cur, raw_next],
                    axis=0, ignore_index=False, sort=False
                )
                #print(f"\n수정({idx}): {current_state}에서 {cur.type_name}의 시작 위치가 이전 공 소유 액션의 종료 위치와 3m 이상 떨어져 있어, 이전 공 소유 액션의 종료 위치로 {cur.type_name}의 시작 위치가 수정됩.\n{window[PRINT_COLS]}")  
            elif cur.result_name == "Successful":
                handler_type = INSERT
                interception_cond = (
                    (not on_the_ball_after_tackle.empty) and
                    (cur.player_id == on_the_ball_after_tackle.iloc[0].player_id) 
                )
                if interception_cond:
                    kwargs = {
                        "type_name": "Interception",
                        "type_id": versa.actiontypes.index("Interception"),
                        "result_name": "Successful",
                        "result_id": versa.results.index("Successful"),

                        "start_x": cur.start_x,
                        "start_y": cur.start_y,
                        "end_x": cur.start_x,
                        "end_y": cur.start_y,
                        
                        "handler_type": handler_type,
                    }
                    new_df = self._create_new_event(window, idx=idx, **kwargs)   
                else:
                    kwargs = {
                        "type_name": "Intervention",
                        "type_id": versa.actiontypes.index("Intervention"),
                        "result_name": "Successful",
                        "result_id": versa.results.index("Successful"),

                        "start_x": cur.start_x,
                        "start_y": cur.start_y,
                        "end_x": cur.start_x,
                        "end_y": cur.start_y,
                        
                        "handler_type": handler_type,
                    }
                    new_df = self._create_new_event(window, idx=idx, **kwargs)   
                
                cur = self._modify_event(cur)    
                window = pd.concat(
                    [raw_prev, cur, new_df, raw_next],
                    axis=0, ignore_index=False, sort=False
                )
            elif cur.result_name == "Unsuccessful":
                # if Unsuccessful tackle is considered as an error, all consecutive actions of the player (carry -> tackle) are considered as errors and deleted
                handler_type = DELETE
                kwargs = {
                    "handler_type": handler_type,
                }
                cur = self._modify_event(cur, **kwargs)

                window = pd.concat(
                    [raw_prev, cur, raw_next],
                    axis=0, ignore_index=False, sort=False
                )
                print(f"\n삭제 ({idx}): {current_state}에서 실패한 {cur.type_name}은 동일한 선수의 연속된 액션으로 간주되어 삭제.\n{window[PRINT_COLS]}")
            else:
                return window, handler_type
                raise ValueError(f"에러({idx}): {current_state}에서 Tackle이 실패할 경우 조건 없이 self-loop이 발생하기 때문에 "
                                 f"Error Handler가 작동하지 않아야 함.\n{window[PRINT_COLS]}")
        elif current_state == "ball_neutral":
            if cur.result_name == "Successful":
                handler_type = INSERT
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
                        
                        "handler_type": handler_type,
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
                        
                        "handler_type": handler_type,
                    }
                    new_df = self._create_new_event(window, idx=idx, **kwargs)
                    
                cur = self._modify_event(cur)
                window = pd.concat(
                    [raw_prev, cur, new_df, raw_next],
                    axis=0, ignore_index=False, sort=False
                )
            else:
                return window, handler_type
                raise ValueError(f"에러({idx}): {current_state}에서 Tackle이 실패할 경우 조건 없이 self-loop이 발생하기 때문에 Error Handler가 작동하지 않아야 함.\n{window[PRINT_COLS]}")
        elif current_state == "post_shot":
            return self.check_Pass(current_state, window, idx)
        elif current_state == "kick_off":
            return self.handle_kick_off(window, idx)
        elif current_state == "set_piece":
            return self.remove_event_after_set_piece(current_state, window, idx)
        else:
            return window, handler_type
            raise ValueError(f"에러({idx}): {current_state}에서 Tackle이 발생할 수 없다.\n{window[PRINT_COLS]}")
        
        return window, handler_type

    def check_Intervention(self, current_state, window, idx):
        handler_type = None
        raw_prev, valid_prev, cur, raw_next, _ = self._get_context(window, idx)

        if current_state == "post_shot":
            return self.check_Pass(current_state, window, idx)
        elif current_state == "kick_off":
            return self.handle_kick_off(window, idx)
        elif current_state == "set_piece":
            return self.remove_event_after_set_piece(current_state, window, idx)
        elif current_state == "in_possession":
            prev_possession_like = valid_prev[valid_prev["type_name"].isin(POSSESSION_LIKE + ON_BALL_LIKE)]
            prev_possession_like = prev_possession_like.iloc[-1]

            same_player = prev_possession_like.player_id == cur.player_id
            gap = (prev_possession_like.end_x - cur.start_x)**2 + (prev_possession_like.end_y - cur.start_y)**2
            within_3m = (
                (not prev_possession_like.empty) and 
                (gap < self.GAP_THRESHOLD**2)
            )
            if not within_3m:
                handler_type = MODIFY
                
                kwargs = {
                    "start_x": prev_possession_like.end_x,
                    "start_y": prev_possession_like.end_y,
                    "end_x": prev_possession_like.end_x,
                    "end_y": prev_possession_like.end_y,
                    
                    "handler_type": handler_type,
                }
                cur = self._modify_event(cur, **kwargs)
                
                window = pd.concat(
                    [raw_prev, cur, raw_next],
                    axis=0, ignore_index=False, sort=False
                )
                #print(f"\n수정({idx}): {current_state}에서 {cur.type_name}의 시작 위치가 이전 공 소유 액션의 종료 위치와 3m 이상 떨어져 있어, 이전 공 소유 액션의 종료 위치로 Tackle의 시작 위치가 수정됩.\n{window[PRINT_COLS]}")
            elif same_player:
                handler_type = MODIFY
                # convert Intervention to Error.
                # 공을 소유한 선수가 intervention을 범할 수는 없음
                # 공을 소유한 이후 ball_neutral 상태로 전이되는 액션이 생략된 경우로. Error로 간주함
                kwargs = {
                    "type_name": "Error",
                    "type_id": versa.actiontypes.index("Error"),
                    "result_name": "Unsuccessful",
                    "result_id": versa.results.index("Unsuccessful"),
                    "start_x": prev_possession_like.end_x,
                    "start_y": prev_possession_like.end_y,
                    "end_x": prev_possession_like.end_x,
                    "end_y": prev_possession_like.end_y,
                    "handler_type": handler_type,
                }
                cur = self._modify_event(cur, **kwargs)
                window = pd.concat(
                    [raw_prev, cur, raw_next],
                    axis=0, ignore_index=False, sort=False
                )
                #print(f"\n수정({idx}): {current_state}에서 Intervention이 공을 소유한 선수가 범한 것으로 간주되어 Error로 수정됩니다.\n{window[PRINT_COLS]}")
            else:
                return window, handler_type
                raise ValueError(f"에러({idx}): {current_state}에서 Intervention이 발생한 경우, Intervention을 범한 선수가 공을 소유한 선수와 달라야 합니다.\n{window[PRINT_COLS]}")
        else:
            return window, handler_type
            raise ValueError(f"에러({idx}): {current_state}에서 Intervention이 발생할 수 없다.\n{window[PRINT_COLS]}")

        return window, handler_type
    
    def check_Interception(self, current_state, window, idx):
        handler_type = None
        raw_prev, valid_prev, cur, raw_next, valid_next = self._get_context(window, idx)

        if current_state == "post_shot":
            return self.check_Pass(current_state, window, idx)
        elif current_state == "kick_off":
            return self.handle_kick_off(window, idx)
        elif current_state == "set_piece":
            return self.remove_event_after_set_piece(current_state, window, idx)
        elif current_state == "ball_neutral":
            handler_type = MODIFY
            # ball_neutral 상태에서 interception이 발생한 경우, recovery로 통일
            kwargs = {
                "type_name": "Recovery",
                "type_id": versa.actiontypes.index("Recovery"),
                "result_name": "Successful",
                "result_id": versa.results.index("Successful"),
                "handler_type": handler_type,
            }
            cur = self._modify_event(cur, **kwargs)
            window = pd.concat(
                [raw_prev, cur, raw_next],
                axis=0, ignore_index=False, sort=False
            )
            #print(f"\n수정({idx}): {current_state}에서 Interception은 Recovery로 수정됩니다.\n{window[PRINT_COLS]}")
        elif current_state == "in_possession":
            prev_possession_like = valid_prev[valid_prev["type_name"].isin(POSSESSION_LIKE + ON_BALL_LIKE)]
            gap = (prev_possession_like.iloc[-1].end_x - cur.start_x)**2 + (prev_possession_like.iloc[-1].end_y - cur.start_y)**2
            within_3m = (
                (not prev_possession_like.empty) and 
                (gap < self.GAP_THRESHOLD**2)
            )
            if not within_3m:
                handler_type = MODIFY
                kwargs = {
                    "start_x": prev_possession_like.iloc[-1].end_x,
                    "start_y": prev_possession_like.iloc[-1].end_y,
                    "end_x": prev_possession_like.iloc[-1].end_x,
                    "end_y": prev_possession_like.iloc[-1].end_y,
                    "handler_type": handler_type,
                }
                cur = self._modify_event(cur, **kwargs)
                window = pd.concat(
                    [raw_prev, cur, raw_next],
                    axis=0, ignore_index=False, sort=False
                )
                #print(f"\n수정({idx}): {current_state}에서 {cur.type_name}의 시작 위치가 이전 공 소유 액션의 종료 위치와 3m 이상 떨어져 있어, 이전 공 소유 액션의 종료 위치로 Tackle의 시작 위치가 수정됩.\n{window[PRINT_COLS]}")
        else:
            return window, handler_type
            raise ValueError(f"에러({idx}): {current_state}에서 Interception이 발생할 수 없다.\n{window[PRINT_COLS]}")

        return window, handler_type
    
    def check_Block(self, current_state, window, idx):
        handler_type = None
        raw_prev, valid_prev, cur, raw_next, valid_next = self._get_context(window, idx)

        if current_state == "in_possession":
            # Swap: 이전 or 이후 어떤 액션(pass, shot..)을 blocking했는지 추적
            prev_pass_or_shot = valid_prev[valid_prev["type_name"].isin(PASS_LIKE + SHOT_LIKE + ["Clearance"])]
            next_pass_or_shot = valid_next[valid_next["type_name"].isin(PASS_LIKE + SHOT_LIKE + ["Clearance"])]

            has_prev = not prev_pass_or_shot.empty
            has_next = not next_pass_or_shot.empty

            if has_prev and has_next:
                # Block을 swap할 때는 이전/이후 둘 다 가능성이 존재하므로 시간 차이를 고려하여 swap한다.
                # ex) Clearance(10s) > Recovery(11s) > Block(12s) > Shot(15s)인 경우, Block은 Clearance를 막은 것으로 간주.
                # 즉, Clearance(10s) > Block(12s) > Recovery(12s+1e-3) > Shot(15s)로 swap
                prev_diff_time = abs(prev_pass_or_shot.iloc[-1].time_seconds - cur.time_seconds)
                next_diff_time = abs(next_pass_or_shot.iloc[0].time_seconds - cur.time_seconds)

                if prev_diff_time < next_diff_time:
                    handler_type = SWAP
                    kwargs = {
                        "handler_type": handler_type,
                    }
                    cur = self._modify_event(cur, **kwargs)
                    
                    swap_idx = prev_pass_or_shot.iloc[-1].name
                    raw_prev.loc[swap_idx+1:, "time_seconds"] = self._impute_forward_from_current(window, idx) # Block 이후에 발생한 이벤트로 간주하고, 시간 보간
                    raw_prev.at[swap_idx, "handler_type"] = handler_type
                    window = pd.concat(
                        [raw_prev.loc[:swap_idx], cur, raw_prev.loc[swap_idx+1:], raw_next], 
                        axis=0, ignore_index=False, sort=False
                    )
                else:
                    handler_type = SWAP
                    kwargs = {
                        "handler_type": handler_type,
                    }
                    cur = self._modify_event(cur, **kwargs)
                    
                    swap_idx = next_pass_or_shot.iloc[0].name
                    raw_next.loc[:swap_idx, "time_seconds"] = self._impute_backward_from_current(window, idx) # Block 이전에 발생한 이벤트로 간주하고, 시간 보간
                    raw_next.at[swap_idx, "handler_type"] = handler_type
                    window = pd.concat(
                        [raw_prev, raw_next.loc[:swap_idx], cur, raw_next.loc[swap_idx+1:]],
                        axis=0, ignore_index=False, sort=False
                    )
            elif not has_prev and has_next:
                handler_type = SWAP
                kwargs = {
                    "handler_type": handler_type,
                }
                cur = self._modify_event(cur, **kwargs)
                
                swap_idx = next_pass_or_shot.iloc[0].name
                raw_next.loc[:swap_idx, "time_seconds"] = self._impute_backward_from_current(window, idx) # Block 이전에 발생한 이벤트로 간주하고, 시간 보간
                raw_next.at[swap_idx, "handler_type"] = handler_type
                window = pd.concat(
                    [raw_prev, raw_next.loc[:swap_idx], cur, raw_next.loc[swap_idx+1:]],
                    axis=0, ignore_index=False, sort=False
                )
            elif has_prev and not has_next:
                handler_type = SWAP
                kwargs = {
                    "handler_type": handler_type,
                }
                cur = self._modify_event(cur, **kwargs)
                
                swap_idx = prev_pass_or_shot.iloc[-1].name
                raw_prev.loc[swap_idx+1:, "time_seconds"] = self._impute_forward_from_current(window, idx) # Block 이후에 발생한 이벤트로 간주하고, 시간 보간
                raw_prev.at[swap_idx, "handler_type"] = handler_type
                window = pd.concat(
                    [raw_prev.loc[:swap_idx], cur, raw_prev.loc[swap_idx+1:], raw_next], 
                    axis=0, ignore_index=False, sort=False
                )
            else:
                print(f"\n보류({idx}): {current_state}에서 Block이 발생한 경우, 이전 또는 이후에 {PASS_LIKE}, {SHOT_LIKE}, [Clearance]가 존재해야 합니다.\n{window[PRINT_COLS]}")
                return window, None
        elif current_state == "kick_off":
            return self.handle_kick_off(window, idx)
        elif current_state == "set_piece":
            return self.remove_event_after_set_piece(current_state, window, idx)
        else:
            return window, handler_type
            raise ValueError(f"에러({idx}): {current_state}에서 {cur.type_name}이 발생할 수 없다.\n{window[PRINT_COLS]}")
        
        return window, handler_type

    def check_Pass_Received(self, current_state, window, idx):
        handler_type = None
        raw_prev, valid_prev, cur, raw_next, _ = self._get_context(window, idx)

        if current_state == "in_transition":
            pass_like = valid_prev[valid_prev["type_name"].isin(PASS_LIKE)]

            if not pass_like.empty and pass_like.iloc[-1].result_name == "Successful":
                # 성공한 패스이면, 그 사이에 어떤 이벤트(block, tackle...)가 끼어있든 received가 있어야한다.
                receive = window[
                    (window["original_event_id"] == pass_like.iloc[-1].relative_event_id) &
                    (window["type_name"] == "Pass Received")
                ]
                if len(receive) > 1:
                    return window, handler_type
                    raise ValueError(f"에러({idx}): {current_state}에서 성공한 패스 이후에 Pass Received 이벤트는 1개여야 한다.\n{window[PRINT_COLS]}")            
                elif len(receive) == 1:
                    received_idx = receive.index[0]

                    if received_idx > idx:
                        handler_type = SWAP
                        # 현재 이벤트 이후에 received 이벤트가 존재하는 경우, received 이벤트를 현재 이벤트 앞으로 이동시킨다.
                        raw_next.at[received_idx, "time_seconds"] = self._impute_closest_previous_time(window, idx)
                        raw_next.at[received_idx, "handler_type"] = handler_type

                        kwargs = {
                            "handler_type": handler_type,
                        }
                        cur = self._modify_event(cur, **kwargs)
                        window = pd.concat(
                            [raw_prev, raw_next.loc[[received_idx]], cur, raw_next.drop(index=received_idx)],
                            axis=0, ignore_index=False, sort=False
                        )
                        print(f"\n스왑 ({idx}): {current_state}에서 성공한 패스 이후에 존재하는 Pass Received가 현재 Pass 앞으로 이동됩니다.\n{window[PRINT_COLS]}")
                    elif received_idx < idx: 
                        # 현재 이벤트 이전에 received 이벤트가 존재하는 경우, 현재 시점과 아무 연관도 없는 이벤트임
                        handler_type = DELETE
                        kwargs = {
                            "handler_type": handler_type,
                        }
                        cur = self._modify_event(cur, **kwargs)
                        
                        window = pd.concat(
                            [raw_prev, cur, raw_next],
                            axis=0, ignore_index=False, sort=False
                        )
                        print(f"\n삭제({idx}): {current_state}에서 아무런 연관도 없는 Pass Received가 발생한다.\n: {window[PRINT_COLS]}")
                else: 
                    handler_type = INSERT
                    # received가 존재하지 않는 경우
                    kwargs = {
                        "original_event_id": f"{pass_like.iloc[-1].original_event_id}_received", # 성공한 패스는 relative_event_id 기반으로 상태 전이를 검사하므로 임의의 값 부여
                        "time_seconds": self._impute_backward_from_current(window, idx), # Pass Received 이벤트가 발생하기 직전의 시간으로 설정

                        "type_name": "Pass Received",
                        "type_id": versa.actiontypes.index("Pass Received"),
                        "result_name": "Successful",
                        "result_id": versa.results.index("Successful"),
                        
                        "start_x": pass_like.iloc[-1].end_x, 
                        "start_y": pass_like.iloc[-1].end_y,
                        "end_x": pass_like.iloc[-1].end_x,
                        "end_y": pass_like.iloc[-1].end_y,
                        
                        "handler_type": handler_type,
                    }

                    # 주의사항: Pass Received 이벤트를 생성할 경우, 항상 이에 대응되는 Pass 이벤트의 relative_* 정보도 업데이트 필요
                    new_df = self._create_new_event(window, idx=idx,**kwargs) 
                    cur = self._modify_event(cur) 
                    raw_prev.loc[pass_like.iloc[-1].name, ["relative_time_seconds", "relative_player_id", "relative_team_id", "relative_event_id"]] = new_df[["time_seconds", "player_id", "team_id", "original_event_id"]].values[0]
                    window = pd.concat(
                        [raw_prev, new_df, cur, raw_next],
                        axis=0, ignore_index=False, sort=False
                    )  
                    
                    #print(f"\n생성({idx}): {current_state}에서 성공한 패스 이후에 Pass Received 이벤트가 생성됩니다.\n{window[PRINT_COLS]}")
            else:
                handler_type = DELETE
                kwargs = {
                    "handler_type": handler_type,
                }
                cur = self._modify_event(cur, **kwargs)
                window = pd.concat(
                    [raw_prev, cur, raw_next],
                    axis=0, ignore_index=False, sort=False
                )
                print(f"\n삭제({idx}): {current_state}에서 Pass Received이전에 성공한 패스가 존재하지 않는다.\n{window[PRINT_COLS]}")
        elif current_state == "ball_neutral":
            # ball_neutral 상태에서 Pass Received이 발생한 경우, recovery로 통일
            handler_type = MODIFY
            kwargs = {
                "type_name": "Recovery",
                "type_id": versa.actiontypes.index("Recovery"),
                "result_name": "Successful",
                "result_id": versa.results.index("Successful"),
                "handler_type": handler_type,
            }
            cur = self._modify_event(cur, **kwargs)
            window = pd.concat(
                [raw_prev, cur, raw_next],
                axis=0, ignore_index=False, sort=False
            )
            #print(f"\n수정({idx}): {current_state}에서 Pass Received은 Recovery로 수정됩니다.\n{window[PRINT_COLS]}")
        else:
            handler_type = DELETE
            kwargs = {
                "handler_type": handler_type,
            }
            cur = self._modify_event(cur, **kwargs)
            window = pd.concat(
                [raw_prev, cur, raw_next],
                axis=0, ignore_index=False, sort=False
            )
            print(f"삭제({idx}): {current_state}에서 Pass Received가 발생할 수 없다.\n{window[PRINT_COLS]}")

        return window, handler_type
 
    def check_Recovery(self, current_state, window, idx):
        handler_type = None
        raw_prev, valid_prev, cur, raw_next, valid_next = self._get_context(window, idx)

        if current_state == "in_possession":
            # Pass Received (Team A) -> ? -> Recovery (Team B)
            # In-possession 상태에서 ball-neutral 상태로 전이되는 액션이 생략된 경우로 간주하여, in-possession 상태에서 ball-neutral 상태로 전이되는 액션 (Error, Intervention)을 삽입함.
            # Error: 이전에 공을 소유한 선수가 실수를 해서 공을 잃어버린 상황.
            # Intervention: 이전에 공을 소유한 선수가 상대 선수의 개입으로 인해 공을 잃어버린 상황.
            # 한계: 이벤트 데이터로 두 상황을 구분할 수 없으므로, 두 액션 간의 team 일치 여부로 구분함. (동일 팀의 선수가 recovery한 경우 Error, 상대 팀의 선수가 recovery한 경우 Intervention으로 간주)
            prev_possession_like = valid_prev[valid_prev['type_name'].isin(POSSESSION_LIKE)]

            if prev_possession_like.empty:
                return window, handler_type
                raise ValueError(f"\n에러({idx}): {current_state}에서 {cur.type_name}가 발생한 경우, 이전에 POSSESSION_LIKE 이벤트가 존재해야 한다.\n{window[PRINT_COLS]}")
            else:
                prev_possession_like = prev_possession_like.iloc[-1]
            
            if prev_possession_like.team_id != cur.team_id: 
                handler_type = INSERT
                kwargs = {
                    "time_seconds": self._impute_closest_previous_time(window, idx), # Recovery 이벤트가 발생하기 직전의 이벤트 시간으로 설정
                    "team_id": cur.team_id,
                    "player_id": np.nan, # 수비한 선수는 데이터로 구분할 수 없으므로 결측값 처리
                    "type_name": "Intervention",
                    "type_id": versa.actiontypes.index("Intervention"),
                    "start_x": cur.start_x,
                    "start_y": cur.start_y,
                    "end_x": cur.start_x,
                    "end_y": cur.start_y,
                    "handler_type": handler_type,
                }
                new_df = self._create_new_event(window, idx=idx, **kwargs) 
                cur = self._modify_event(cur)
                window = pd.concat(
                    [raw_prev, new_df, cur, raw_next], 
                    axis=0, ignore_index=False, sort=False
                )
            else:
                handler_type = INSERT
                kwargs = {
                    "time_seconds": self._impute_closest_previous_time(window, idx), 
                    "team_id": prev_possession_like.team_id,
                    "player_id": prev_possession_like.player_id, # 이전에 공을 소유한 선수의 Error로 간주
                    "type_name": "Error",
                    "type_id": versa.actiontypes.index("Error"),
                    "start_x": prev_possession_like.end_x,
                    "start_y": prev_possession_like.end_y,
                    "end_x": prev_possession_like.end_x,
                    "end_y": prev_possession_like.end_y,
                    "handler_type": handler_type,
                }
                new_df = self._create_new_event(window, idx=idx, **kwargs)   
                cur = self._modify_event(cur)
                window = pd.concat(
                    [raw_prev, new_df, cur, raw_next], 
                    axis=0, ignore_index=False, sort=False
                )
                print(f"\n삽입({idx}): {current_state}에서 Recovery 이전에 공을 소유한 팀이 동일한 팀의 액션이 존재하여 Error 이벤트가 삽입됩니다.\n{window[PRINT_COLS]}")
        elif current_state == "post_shot":
            return self.check_Pass(current_state, window, idx)   
        elif current_state == "set_piece": # foul로 인해 공이 중립상태가 된 이후, recovery가 발생한 경우
            return self.remove_event_after_set_piece(current_state, window, idx)
        elif current_state == "kick_off":
            return self.handle_kick_off(window, idx)
        elif current_state == "in_transition": # ball-neutral 상태로 전이되는 액션 (block, intervention) 이 생략된 경우.
            pass_like = valid_prev[valid_prev["type_name"].isin(PASS_LIKE)]

            if not pass_like.empty:
                pass_team_id = pass_like.iloc[-1].team_id
                opponent_team_id = [team_id for team_id in self.team_ids if team_id != pass_team_id][0]
                if cur.team_id == pass_team_id:
                    if pass_like.iloc[-1].result_name == "Successful":
                        receive = window[
                            (window["original_event_id"] == pass_like.iloc[-1].relative_event_id) &
                            (window["type_name"] == "Pass Received")
                        ]
                        if receive.empty:
                            handler_type = MODIFY
                            kwargs = {
                                "type_name": "Pass Received",
                                "type_id": versa.actiontypes.index("Pass Received"),
                                "result_name": "Successful",
                                "result_id": versa.results.index("Successful"),
                                "handler_type": handler_type,
                            }
                            cur = self._modify_event(cur, **kwargs)
                            
                            raw_prev.loc[pass_like.iloc[-1].name, ["relative_time_seconds", "relative_player_id", "relative_team_id", "relative_event_id"]] = cur[["time_seconds", "player_id", "team_id", "original_event_id"]].values[0]
                            window = pd.concat(
                                [raw_prev, cur, raw_next],
                                axis=0, ignore_index=False, sort=False
                            )
                        else:
                            return window, handler_type
                            raise ValueError(f"디버깅({idx}): {current_state}에서 Recovery 이전의 Pass Like 이벤트가 성공한 경우, Pass Received 이벤트가 존재해야 함.\n{window[PRINT_COLS]}")
                    elif pass_like.iloc[-1].result_name == "Blocked":
                        # Pass (blocked) -> ? -> Recovert
                        handler_type = INSERT
                        kwargs = {
                            "time_seconds": self._impute_closest_previous_time(window, idx), 
                            
                            # "team_id": [team_id for team_id in self.team_ids if team_id != shot.iloc[-1].team_id][0],
                            "team_id": np.nan, # TODO: block, deflection, hit이 통합되므로써 명확한 팀 구분이 어려움.
                            "player_id": np.nan,
                            
                            "type_name": "Block",
                            "type_id": versa.actiontypes.index("Block"),
                            "result_name": "Successful",
                            "result_id": versa.results.index("Successful"),
                            
                            "start_x": pass_like.iloc[-1].end_x,
                            "start_y": pass_like.iloc[-1].end_y,
                            "end_x": pass_like.iloc[-1].end_x,
                            "end_y": pass_like.iloc[-1].end_y,
                            "handler_type": handler_type,
                        }
                        new_df = self._create_new_event(window, idx=idx, **kwargs)
                        cur = self._modify_event(cur)
                        window = pd.concat(
                            [raw_prev, new_df, cur, raw_next],
                            axis=0, ignore_index=False, sort=False
                        )
                        print(f"\n삽입 ({idx}): {current_state}에서 Recovery 이전에 성공하지 못한 Pass Like 이벤트가 존재하여 Block 이벤트가 삽입됩니다.\n{window[PRINT_COLS]}")
                    else:
                        return window, handler_type
                        raise ValueError(f"디버깅({idx}): {current_state}에서 Recovery 이전의 Pass Like 이벤트가 실패한 경우, 핸들러 로직이 동작하면 안됨.\n{window[PRINT_COLS]}")
                elif cur.team_id == opponent_team_id:
                    handler_type = MODIFY
                    kwargs = {
                        "type_name": "Interception",
                        "type_id": versa.actiontypes.index("Interception"),
                        "result_name": "Successful",
                        "result_id": versa.results.index("Successful"),
                        "handler_type": handler_type,
                    }
                    cur = self._modify_event(cur, **kwargs)
                    
                    window = pd.concat(
                        [raw_prev, cur, raw_next],
                        axis=0, ignore_index=False, sort=False
                    )
                    #print(f"\n수정({idx}): {current_state}에서 Recovery 이전의 Pass Like 이벤트의 팀과 다르면 Interception으로 수정됨.\n{window[PRINT_COLS]}")
                else:
                    return window, handler_type
                    raise ValueError(f"디버깅({idx}): {current_state}에서 Recovery 이전의 Pass Like 이벤트의 팀과 동일하면 핸들러 로직이 동작하면 안됨.\n{window[PRINT_COLS]}")
            else:
                return window, handler_type
                raise ValueError(f"에러({idx}): {current_state}에서 Recovery 이전에 Pass Like 이벤트가 존재해야 합니다.\n{window[PRINT_COLS]}")
        else:
            return window, handler_type
            raise ValueError(f"에러({idx}): {current_state}에서 Recovery가 발생할 수 없다.\n{window[PRINT_COLS]}")

        return window, handler_type

    def check_Foul(self, current_state, window, idx):
        if current_state == "kick_off":
            return self.handle_kick_off(window, idx)
        return window, None

    def check_Error(self, current_state, window, idx):
        handler_type = None
        raw_prev, valid_prev, cur, raw_next, valid_next = self._get_context(window, idx)

        if current_state in ["post_shot", "in_possession"]:
            return self.check_Pass(current_state, window, idx)
        elif current_state == "set_piece":
            return self.remove_event_after_set_piece(current_state, window, idx)
        else:
            return window, handler_type
            raise ValueError(f"에러({idx}):{current_state}에서 Error가 발생할 수 없다.\n{window[PRINT_COLS]}")
            
        return window, handler_type

    def check_Carry(self, current_state, window, idx):
        handler_type = None
        raw_prev, valid_prev, cur, raw_next, valid_next = self._get_context(window, idx)

        if current_state in ["in_transition", "ball_neutral", "post_shot"]:
            return self.check_Pass(current_state, window, idx) # Pass가 발생했을 때, 처리하는 handler logic과 동일
        elif current_state == "in_possession":   
            # case1: carry의 이동 거리가 3미터 미만인 경우, 제거

            # case2: 이전 possession event와 거리가 3미터 이상 벌어진 경우, Carry 이벤트를 새로 생성
            prev_possession_like = valid_prev[valid_prev['type_name'].isin(POSSESSION_LIKE)]
            prev_possession_like = prev_possession_like.iloc[-1]
            same_player = prev_possession_like.player_id == cur.player_id
            
            if same_player: # 같은 선수이면, 오직 gap 문제만 고려
                same_event = prev_possession_like.type_name == cur.type_name
                far_enough = (prev_possession_like.end_x - cur.start_x)**2 + (prev_possession_like.end_y - cur.start_y)**2 >= self.GAP_THRESHOLD**2
                beyond_3m = (cur.end_x - cur.start_x) ** 2 + (cur.end_y - cur.start_y) ** 2 >= self.GAP_THRESHOLD**2

                if same_event: # 같은 선수이면, 오직 gap 문제만 고려
                    handler_type = DELETE
                    # ex) Carry1 -> Carry2가 발생한 경우, 병합 (Carry2는 제거하고 Carry1의 종료 위치, 시점 정보를 Carry2로 업데이트)
                    kwargs = {
                        "handler_type": handler_type,
                    }
                    cur = self._modify_event(cur, **kwargs)
                    
                    raw_prev.loc[prev_possession_like.name, ["relative_time_seconds", "end_x", "end_y"]] = cur[["time_seconds", "end_x", "end_y"]].values[0]
                    window = pd.concat(
                        [raw_prev, cur, raw_next],
                        axis=0, ignore_index=False, sort=False
                    )
                else:
                    if far_enough: # is_valid_attacking_gap
                        handler_type = MODIFY
                        # ex) Pass Received -> Pass 간 gap이 3m 이내로 벌어진 경우
                        kwargs = {
                            "time_seconds": prev_possession_like.time_seconds,
                            "start_x": prev_possession_like.end_x,
                            "start_y": prev_possession_like.end_y,
                            "handler_type": handler_type,
                        }
                        cur = self._modify_event(cur, **kwargs)

                        window = pd.concat(
                            [raw_prev, cur, raw_next],
                            axis=0, ignore_index=False, sort=False
                        )
                        #print(f"\n수정({idx}): {current_state}에서 이전 POSSESSION_LIKE과 동일한 선수 ({cur.type_name}) 가 {self.GAP_THRESHOLD} meter 이상 이동하여 다른 이벤트가 발생했지만, 이전 POSSESSION_LIKE의 종료 위치와 현재 이벤트의 시작 위치가 {self.GAP_THRESHOLD} meter 이내로 벌어져 있어, 현재 이벤트의 시작 위치가 이전 POSSESSION_LIKE의 종료 위치로 수정됩니다.\n{window[PRINT_COLS]}")
                    elif not beyond_3m: # is_valid_carry_gap
                        handler_type = DELETE
                        kwargs = {
                            "handler_type": handler_type,
                        }
                        cur = self._modify_event(cur, **kwargs)
                        window = pd.concat(
                            [raw_prev, cur, raw_next],
                            axis=0, ignore_index=False, sort=False
                        )
                        #print(f"\n삭제 ({idx}): {current_state}에서 Carry의 이동거리가 {self.GAP_THRESHOLD} meter 미만입니다.\n{window[PRINT_COLS]}")
                    else:
                        return window, handler_type
                        raise ValueError(f"에러({idx}): {current_state}에서 Carry 핸들링이 불가능합니다.\n{window[PRINT_COLS]}")
            else:
                # ex) Pass Received / Interception(Player 1) -> Carry(Player 2)의 경우
                # In-possession 상태에서 소유권이 변경되는 액션이 생략된 경우 / Player 정보 오류
                # 실제 영상을 분석한 결과, 후자의 경우만 등장하므로 Player 정보를 수정함
                # 한계: 두 액션의 선수 정보 중, 어느 선수 정보를 기준으로 수정할지는 알 수 없으므로, 이전 소유한 액션 선수 정보를 기준으로 수정
                if prev_possession_like.team_id != cur.team_id:
                    handler_type = INSERT
                    kwargs = {
                        "time_seconds": self._impute_closest_previous_time(window, idx),
                        "type_name": "Interception", # Interception 이벤트 생성
                        "type_id": versa.actiontypes.index("Interception"),
                        "start_x": prev_possession_like.start_x, 
                        "start_y": prev_possession_like.start_y,
                        "end_x": prev_possession_like.start_x,
                        "end_y": prev_possession_like.start_y,
                        "handler_type": handler_type,
                    }
                    new_df = self._create_new_event(window, idx=idx, **kwargs)
                    cur = self._modify_event(cur)
                    window = pd.concat(
                        [raw_prev, new_df, cur, raw_next],
                        axis=0, ignore_index=False, sort=False
                    )
                    #print(f"\n생성({idx}): {current_state}에서 이전 {prev_possession_like.type_name} 이벤트의 팀과 현재 이벤트 ({cur.type_name})의 팀이 다르므로 Interception 이벤트가 생성됨.\n{window[PRINT_COLS]}")
                else:
                    handler_type = MODIFY
                    kwargs = {
                        "player_id": prev_possession_like.player_id, # 이전 소유한 액션의 선수 정보로 수정
                        "handler_type": handler_type,
                    }
                    cur = self._modify_event(cur, **kwargs)

                    window = pd.concat(
                        [raw_prev, cur, raw_next],
                        axis=0, ignore_index=False, sort=False
                    )
                    #print(f"\n수정({idx}): {current_state}에서 이전 POSSESSION_LIKE 이벤트의 팀과 현재 이벤트의 팀이 동일하지만 선수 정보가 다릅니다. 선수 정보를 이전 POSSESSION_LIKE 이벤트의 선수 정보로 수정합니다.\n{window[PRINT_COLS]}")
        elif current_state == "set_piece":
            return self.remove_event_after_set_piece(current_state, window, idx)
        elif current_state == "kick_off":
            return self.handle_kick_off(window, idx)
        else:
            return window, handler_type
            raise ValueError(f"에러({idx}):{current_state}에서 Carry가 발생할 수 없다.\n{window[PRINT_COLS]}")
        
        return window, handler_type

    def check_Take_On(self, current_state, window, idx):
        handler_type = None
        raw_prev, valid_prev, cur, raw_next, valid_next = self._get_context(window, idx)

        if current_state == "kick_off":
            return self.handle_kick_off(window, idx)
        elif current_state == "set_piece":
            return self.remove_event_after_set_piece(current_state, window, idx)
        elif current_state == "in_possession":
            prev_possession_like = valid_prev[valid_prev['type_name'].isin(POSSESSION_LIKE)]
            prev_possession_like = prev_possession_like.iloc[-1]

            same_player = prev_possession_like.player_id == cur.player_id
            if same_player: # 같은 선수이면, 오직 gap 문제만 고려
                far_enough = (prev_possession_like.end_x - cur.start_x)**2 + (prev_possession_like.end_y - cur.start_y)**2 >= self.GAP_THRESHOLD**2

                if far_enough:
                    handler_type = INSERT
                    # ex) Pass Received -> Pass 간 gap이 3m 이내로 벌어진 경우
                    kwargs = {
                        "time_seconds": prev_possession_like.time_seconds,
                        "type_name": "Carry", # carry event 생성
                        "type_id": versa.actiontypes.index("Carry"),
                        "start_x": prev_possession_like.start_x, 
                        "start_y": prev_possession_like.start_y,
                        "end_x": cur.start_x,
                        "end_y": cur.start_y,
                        "handler_type": handler_type,
                    }
                    new_df = self._create_new_event(window, idx=idx, **kwargs)
                    cur = self._modify_event(cur)
                    window = pd.concat(
                        [raw_prev, new_df, cur, raw_next],
                        axis=0, ignore_index=False, sort=False
                    )
                    #print(f"\n생성({idx}): {current_state}에서 이전 {prev_possession_like.type_name}과 동일한 선수 ({cur.type_name}) 가 {self.GAP_THRESHOLD}미터 이상 이동하여 다른 이벤트가 발생함.\n{window[PRINT_COLS]}")
                else:
                    return window, handler_type
                    raise ValueError(f"에러({idx}): {current_state}에서 {cur.type_name}의 이동거리가 {self.GAP_THRESHOLD}미터 미만입니다.\n{window[PRINT_COLS]}")
            else:
                # ex) Pass Received / Interception(Player 1) -> Take-On(Player 2)의 경우
                # In-possession 상태에서 소유권이 변경되는 액션이 생략된 경우 / Player 정보 오류
                # 실제 영상을 분석한 결과, 후자의 경우만 등장하므로 Player 정보를 수정함
                # 한계: 두 액션의 선수 정보 중, 어느 선수 정보를 기준으로 수정할지는 알 수 없으므로, 이전 소유한 액션 선수 정보를 기준으로 수정
                if prev_possession_like.team_id != cur.team_id:
                    handler_type = INSERT
                    kwargs = {
                        "time_seconds": self._impute_closest_previous_time(window, idx),
                        "type_name": "Interception", # Interception 이벤트 생성
                        "type_id": versa.actiontypes.index("Interception"),
                        "start_x": prev_possession_like.start_x, 
                        "start_y": prev_possession_like.start_y,
                        "end_x": prev_possession_like.start_x, 
                        "end_y": prev_possession_like.start_y,
                        "handler_type": handler_type,
                    }
                    new_df = self._create_new_event(window, idx=idx, **kwargs)
                    cur = self._modify_event(cur)
                    window = pd.concat(
                        [raw_prev, new_df, cur, raw_next],
                        axis=0, ignore_index=False, sort=False
                    )
                    #print(f"\n생성({idx}): {current_state}에서 이전 {prev_possession_like.type_name} 이벤트의 팀과 현재 이벤트 ({cur.type_name})의 팀이 다르므로 Interception 이벤트가 생성됨.\n{window[PRINT_COLS]}")
                else:
                    handler_type = MODIFY
                    kwargs = {
                        "player_id": prev_possession_like.player_id, # 이전 소유한 액션의 선수 정보로 수정
                        "handler_type": handler_type,
                    }
                    cur = self._modify_event(cur, **kwargs)
                    window = pd.concat(
                        [raw_prev, cur, raw_next],
                        axis=0, ignore_index=False, sort=False
                    )
                    #print(f"\n수정({idx}): {current_state}에서 이전 POSSESSION_LIKE 이벤트의 팀과 현재 이벤트의 팀이 동일하지만 선수 정보가 다릅니다. 선수 정보를 이전 POSSESSION_LIKE 이벤트의 선수 정보로 수정합니다.\n{window[PRINT_COLS]}")
        else:
            return self.check_Pass(current_state, window, idx)

        return window, handler_type
    
    def check_Shot(self, current_state, window, idx):
        handler_type = None
        raw_prev, valid_prev, cur, raw_next, valid_next = self._get_context(window, idx)

        if current_state in ["in_transition", "ball_neutral", "in_possession"]:
            return self.check_Pass(current_state, window, idx)
        elif current_state == "post_shot": # 생성: post_shot상태에서 슛이 또 발생한 경우, 누군가 공을 잡은 경우
            handler_type = INSERT
            kwargs = {
                "type_name": "Recovery",
                "type_id": versa.actiontypes.index("Recovery"),
                "start_x": cur.start_x,
                "start_y": cur.start_y,
                "end_x": cur.start_x,  
                "end_y": cur.start_y,
                "handler_type": handler_type,
            }
            new_df = self._create_new_event(window, idx=idx, **kwargs)
            cur = self._modify_event(cur)
            window = pd.concat(
                [raw_prev, new_df, cur, raw_next],
                axis=0, ignore_index=False, sort=False
            )
        elif current_state == "kick_off":
            return self.handle_kick_off(window, idx)
        elif current_state == "set_piece":
            return self.remove_event_after_set_piece(current_state, window, idx)
        else:
            return window, handler_type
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
    
    def check_Pass(self, current_state, window, idx):
        handler_type = None
        raw_prev, valid_prev, cur, raw_next, valid_next = self._get_context(window, idx)

        if current_state == "in_transition": # in-possession 상태로 전이되는 액션이 생략된 경우.
            """
                이전 이벤트에 성공한 패스가 있다면, 무조건 received 이벤트가 발생해야하는 것이므로 중간에 tackle, block이 껴있든 말든 received 이벤트를 생성한다.
                이전 이벤트에 실패한 패스가 있다면, received 이벤트가 존재하면 안되므로 received 이벤트를 제거한다.
            """
            pass_like = valid_prev[valid_prev["type_name"].isin(PASS_LIKE)]

            if not pass_like.empty and pass_like.iloc[-1].result_name == "Successful":  
                # 성공한 패스이면, 그 사이에 어떤 이벤트(block, tackle...)가 끼어있든 received가 있어야한다.
                receive = window[
                    (window["original_event_id"] == pass_like.iloc[-1].relative_event_id) &
                    (window["type_name"] == "Pass Received")
                ]
                if len(receive) > 1:
                    return window, handler_type
                    raise ValueError(f"에러({idx}): {current_state}에서 성공한 패스 이후에 Pass Received 이벤트는 1개여야 한다.\n{window[PRINT_COLS]}")            
                elif len(receive) == 1:
                    received_idx = receive.index[0]

                    if received_idx > idx:
                        handler_type = SWAP
                        # 현재 이벤트 이후에 received 이벤트가 존재하는 경우, received 이벤트를 현재 이벤트 앞으로 이동시킨다.
                        raw_next.at[received_idx, "time_seconds"] = self._impute_closest_previous_time(window, idx)
                        raw_next.at[received_idx, "handler_type"] = handler_type
                        kwargs = {
                            "handler_type": handler_type,
                        }
                        cur = self._modify_event(cur, **kwargs)
                        window = pd.concat(
                            [raw_prev, raw_next.loc[[received_idx]], cur, raw_next.drop(index=received_idx)],
                            axis=0, ignore_index=False, sort=False
                        )
                        print(f"\n스왑 ({idx}): {current_state}에서 성공한 패스 이후에 존재하는 Pass Received가 현재 Pass 앞으로 이동됩니다.\n{window[PRINT_COLS]}")
                    elif received_idx < idx:  # 현재 이벤트 이전에 received 이벤트가 존재하는 경우
                        if pass_like.iloc[-1].team_id == cur.team_id: # 이전 패스의 receive는 이미 존재하므로, 현재 pass의 receive 정보 생성
                            handler_type = INSERT
                            kwargs = {
                                "original_event_id": f"{pass_like.iloc[-1].original_event_id}_received", # 성공한 패스는 relative_event_id 기반으로 상태 전이를 검사하므로 임의의 값 부여
                                "time_seconds": self._impute_backward_from_current(window, idx), # Pass Received 이벤트가 발생하기 직전의 시간으로 설정

                                "type_name": "Pass Received",
                                "type_id": versa.actiontypes.index("Pass Received"),
                                "result_name": "Successful",
                                "result_id": versa.results.index("Successful"),
                                
                                "start_x": pass_like.iloc[-1].end_x, 
                                "start_y": pass_like.iloc[-1].end_y,
                                "end_x": pass_like.iloc[-1].end_x,
                                "end_y": pass_like.iloc[-1].end_y,
                                "handler_type": handler_type,
                            }

                            # 주의사항: Pass Received 이벤트를 생성할 경우, 항상 이에 대응되는 Pass 이벤트의 relative_* 정보도 업데이트 필요
                            new_df = self._create_new_event(window, idx=idx,**kwargs) 
                            raw_prev.loc[pass_like.iloc[-1].name, ["relative_time_seconds", "relative_player_id", "relative_team_id", "relative_event_id"]] = new_df[["time_seconds", "player_id", "team_id", "original_event_id"]].values[0]
                            cur = self._modify_event(cur)
                            window = pd.concat(
                                [raw_prev, new_df, cur, raw_next],
                                axis=0, ignore_index=False, sort=False
                            )  
                            
                            #print(f"\n생성({idx}): {current_state}에서 성공한 패스 이후에 Pass Received 이벤트가 생성됩니다.\n{window[PRINT_COLS]}")
                        else:
                            return window, handler_type
                            raise ValueError(f"에러({idx}): {current_state}에서 성공한 패스 이후에 존재하는 Pass Received의 팀이 성공한 패스의 팀과 다르다.\n{window[PRINT_COLS]}")
                    else:
                        return window, handler_type
                        raise ValueError(f"에러({idx}): {current_state}에서 성공한 패스 이후에 Pass Received 이벤트의 인덱스가 현재 인덱스와 동일할 수 없다.\n{window[PRINT_COLS]}")
                else:
                    handler_type = INSERT
                    # received가 존재하지 않는 경우
                    kwargs = {
                        "original_event_id": f"{pass_like.iloc[-1].original_event_id}_received", # 성공한 패스는 relative_id 기반으로 상태 전이를 검사하므로 임의의 값 부여
                        "time_seconds": self._impute_backward_from_current(window, idx), # Pass Received 이벤트가 발생하기 직전의 시간으로 설정
                        "type_name": "Pass Received",
                        "type_id": versa.actiontypes.index("Pass Received"),
                        "result_name": "Successful",
                        "result_id": versa.results.index("Successful"),
                        "start_x": pass_like.iloc[-1].end_x, 
                        "start_y": pass_like.iloc[-1].end_y,
                        "end_x": pass_like.iloc[-1].end_x,
                        "end_y": pass_like.iloc[-1].end_y,
                        "handler_type": handler_type,
                    }

                    # 주의사항: Pass Received 이벤트를 생성할 경우, 항상 이에 대응되는 Pass 이벤트의 relative_* 정보도 업데이트 필요
                    new_df = self._create_new_event(window, idx=idx,**kwargs) 
                    raw_prev.loc[pass_like.iloc[-1].name, ["relative_time_seconds", "relative_player_id", "relative_team_id", "relative_event_id"]] = new_df[["time_seconds", "player_id", "team_id", "original_event_id"]].values[0]
                    cur = self._modify_event(cur)
                    window = pd.concat(
                        [raw_prev, new_df, cur, raw_next],
                        axis=0, ignore_index=False, sort=False
                    )  
                    #print(f"\n생성({idx}): {current_state}에서 성공한 패스 이후에 Pass Received 이벤트가 생성됩니다.\n{window[PRINT_COLS]}")
            elif not pass_like.empty and pass_like.result_name.iloc[-1] == "Unsuccessful": 
                # 실패한 패스이후 상대팀이 공을 소유한 경우, interception or recovery 이벤트를 생성한다.
                # 주의 사항: 실패한 pass_like과 현재 이벤트(Pass) 사이에 다른 이벤트가 존재해도 팀이 다르면 interception
                # ex1) 실패한 Pass(A팀) -> Pass(B팀)의 경우, 실패한 Pass(A팀) -> interception(B팀) -> Pass(B팀)
                # ex2) 실패한 Pass(A팀) -> block(B) -> Pass(B팀)의 경우, 실패한 Pass(A팀) -> block(B) -> interception(B팀) -> Pass(B팀)
                pass_team_id = pass_like.iloc[-1].team_id
                opponet_team_id = [team_id for team_id in self.team_ids if team_id != pass_team_id][0]
                
                if cur.team_id == pass_team_id:
                    handler_type = INSERT
                    kwargs = {
                        "type_name": "Recovery",
                        "type_id": versa.actiontypes.index("Recovery"),
                        
                        "start_x": pass_like.iloc[-1].end_x,
                        "start_y": pass_like.iloc[-1].end_y,
                        "end_x": pass_like.iloc[-1].end_x,
                        "end_y": pass_like.iloc[-1].end_y,
                        "handler_type": handler_type,
                    }
                elif cur.team_id == opponet_team_id:
                    handler_type = INSERT
                    kwargs = {
                        "type_name": "Interception",
                        "type_id": versa.actiontypes.index("Interception"),

                        "start_x": pass_like.iloc[-1].end_x,
                        "start_y": pass_like.iloc[-1].end_y,
                        "end_x": pass_like.iloc[-1].end_x,
                        "end_y": pass_like.iloc[-1].end_y,
                        "handler_type": handler_type,
                    }
                else:
                    # pass_like의 팀 정보가 결측치인 경우, pass_like 이전 공을 소유한 이벤트를 추적하여 recovery or interception 구분
                    prev_possession_like = valid_prev[
                        (valid_prev['type_name'].isin(POSSESSION_LIKE)) &
                        (valid_prev.index < pass_like.iloc[-1].name) # pass_like 이전 이벤트만 고려
                    ]
                    if not prev_possession_like.empty and prev_possession_like.iloc[-1].team_id == cur.team_id:
                        handler_type = INSERT
                        kwargs = {
                            "type_name": "Recovery",
                            "type_id": versa.actiontypes.index("Recovery"),
                            "start_x": pass_like.iloc[-1].end_x,
                            "start_y": pass_like.iloc[-1].end_y,
                            "end_x": pass_like.iloc[-1].end_x,
                            "end_y": pass_like.iloc[-1].end_y,
                            "handler_type": handler_type,
                        }
                    elif not prev_possession_like.empty and prev_possession_like.iloc[-1].team_id == opponet_team_id:
                        handler_type = INSERT
                        kwargs = {
                            "type_name": "Interception",
                            "type_id": versa.actiontypes.index("Interception"),
                            "start_x": pass_like.iloc[-1].end_x,
                            "start_y": pass_like.iloc[-1].end_y,
                            "end_x": pass_like.iloc[-1].end_x,
                            "end_y": pass_like.iloc[-1].end_y,
                            "handler_type": handler_type,
                        }
                    else:
                        return window, handler_type
                        raise ValueError(f"에러({idx}): {current_state}에서 Recovery or Interception 구분 불가. \
                                        pass_like 팀 ID: {pass_team_id}, 현재 이벤트 팀 ID: {cur.team_id}, opponet 팀 ID: {opponet_team_id} \
                                        \n{window[PRINT_COLS]}")
                
                new_df = self._create_new_event(window, idx=idx,**kwargs)
                cur = self._modify_event(cur)
                window = pd.concat(
                    [raw_prev, new_df, cur, raw_next],
                    axis=0, ignore_index=False, sort=False
                )
            elif not pass_like.empty and pass_like.result_name.iloc[-1] == "Blocked":
                # Pass (blocked) -> ? -> Pass의 경우
                handler_type = INSERT
                kwargs = {
                    "time_seconds": self._impute_closest_previous_time(window, idx),
                    
                    # "team_id": [team_id for team_id in self.team_ids if team_id != shot.iloc[-1].team_id][0],
                    "team_id": np.nan, # TODO: block, deflection, hit이 통합되므로써 명확한 팀 구분이 어려움.
                    "player_id": np.nan,
                    
                    "type_name": "Block",
                    "type_id": versa.actiontypes.index("Block"),
                    "result_name": "Successful",
                    "result_id": versa.results.index("Successful"),
                    
                    "start_x": pass_like.iloc[-1].end_x,
                    "start_y": pass_like.iloc[-1].end_y,
                    "end_x": pass_like.iloc[-1].end_x,
                    "end_y": pass_like.iloc[-1].end_y,
                    "handler_type": handler_type,
                }
                new_df = self._create_new_event(window, idx=idx,**kwargs)
                cur = self._modify_event(cur)
                window = pd.concat(
                    [raw_prev, new_df, cur, raw_next],
                    axis=0, ignore_index=False, sort=False
                )
            else:
                if not pass_like.empty:
                    # 패스의 결과가 명확하지 않은 경우, pass_like의 팀과 현재 이벤트의 팀을 비교하여 recovery or interception 생성
                    pass_team_id = pass_like.iloc[-1].team_id
                    opponet_team_id = [team_id for team_id in self.team_ids if team_id != pass_team_id][0]
                    
                    if cur.team_id == pass_team_id:
                        handler_type = INSERT
                        kwargs = {
                            "type_name": "Recovery",
                            "type_id": versa.actiontypes.index("Recovery"),
                            
                            "start_x": pass_like.iloc[-1].end_x,
                            "start_y": pass_like.iloc[-1].end_y,
                            "end_x": pass_like.iloc[-1].end_x,
                            "end_y": pass_like.iloc[-1].end_y,
                            "handler_type": handler_type,

                        }
                    elif cur.team_id == opponet_team_id:
                        handler_type = INSERT
                        kwargs = {
                            "type_name": "Interception",
                            "type_id": versa.actiontypes.index("Interception"),

                            "start_x": pass_like.iloc[-1].end_x,
                            "start_y": pass_like.iloc[-1].end_y,
                            "end_x": pass_like.iloc[-1].end_x,
                            "end_y": pass_like.iloc[-1].end_y,
                            "handler_type": handler_type,
                        }
                    else:
                        # pass_like의 팀 정보가 결측치인 경우, pass_like 이전 공을 소유한 이벤트를 추적하여 recovery or interception 구분
                        prev_possession_like = valid_prev[
                            (valid_prev['type_name'].isin(POSSESSION_LIKE)) &
                            (valid_prev.index < pass_like.iloc[-1].name) # pass_like 이전 이벤트만 고려
                        ]
                        if not prev_possession_like.empty and prev_possession_like.iloc[-1].team_id == cur.team_id:
                            handler_type = INSERT
                            kwargs = {
                                "type_name": "Recovery",
                                "type_id": versa.actiontypes.index("Recovery"),
                                
                                "start_x": pass_like.iloc[-1].end_x,
                                "start_y": pass_like.iloc[-1].end_y,
                                "end_x": pass_like.iloc[-1].end_x,
                                "end_y": pass_like.iloc[-1].end_y,
                                "handler_type": handler_type,
                            }
                        elif not prev_possession_like.empty and prev_possession_like.iloc[-1].team_id == opponet_team_id:
                            handler_type = INSERT
                            kwargs = {
                                "type_name": "Interception",
                                "type_id": versa.actiontypes.index("Interception"),

                                "start_x": pass_like.iloc[-1].end_x,
                                "start_y": pass_like.iloc[-1].end_y,
                                "end_x": pass_like.iloc[-1].end_x,
                                "end_y": pass_like.iloc[-1].end_y,
                                "handler_type": handler_type,
                            }
                        else:
                            return window, handler_type
                            raise ValueError(f"에러({idx}): {current_state}에서 Recovery or Interception 구분 불가. \
                                            pass_like 팀 ID: {pass_team_id}, 현재 이벤트 팀 ID: {cur.team_id}, opponet 팀 ID: {opponet_team_id} \
                                            \n{window[PRINT_COLS]}")
                    
                    new_df = self._create_new_event(window, idx=idx,**kwargs)
                    cur = self._modify_event(cur)
                    window = pd.concat(
                        [raw_prev, new_df, cur, raw_next],
                        axis=0, ignore_index=False, sort=False
                    )
                else:
                    return window, handler_type
                    raise ValueError(f"에러({idx}): {current_state}에서 Pass 이전에 반드시 Pass Like 이벤트가 존재해야 합니다.\n{window[PRINT_COLS]}")
        elif current_state == "ball_neutral":
            handler_type = INSERT
            kwargs = {
                "type_name": "Recovery",
                "type_id": versa.actiontypes.index("Recovery"),
                "start_x": cur.start_x,
                "start_y": cur.start_y,
                "end_x": cur.start_x,  
                "end_y": cur.start_y,
                "handler_type": handler_type,
            }
            new_df = self._create_new_event(window, idx=idx, **kwargs)   
            cur = self._modify_event(cur)
            window = pd.concat(
                [raw_prev, new_df, cur, raw_next],
                axis=0, ignore_index=False, sort=False
            )
        elif current_state == "post_shot": 
            # shot의 결과 정보를 바탕으로 block, goal post, goal miss 이벤트 생성
            shot = valid_prev[valid_prev["type_name"].isin(SHOT_LIKE)]

            if not shot.empty and shot.iloc[-1].result_name == "Blocked":   
                handler_type = INSERT
                kwargs = {
                    "time_seconds": self._impute_closest_previous_time(window, idx),

                    # "team_id": [team_id for team_id in self.team_ids if team_id != shot.iloc[-1].team_id][0],
                    "team_id": np.nan, # TODO: block, deflection, hit이 통합되므로써 명확한 팀 구분이 어려움.
                    "player_id": np.nan,

                    "type_name": "Block",
                    "type_id": versa.actiontypes.index("Block"),

                    "start_x": shot.iloc[-1].end_x,
                    "start_y": shot.iloc[-1].end_y,
                    "end_x": shot.iloc[-1].end_x,
                    "end_y": shot.iloc[-1].end_y,
                }
                new_df = self._create_new_event(window, idx=idx, **kwargs)
                cur = self._modify_event(cur)
                window = pd.concat(
                    [raw_prev, new_df, cur, raw_next], 
                    axis=0, ignore_index=False, sort=False
                )   
            elif not shot.empty and shot.iloc[-1].result_name == "Goal Miss":
                handler_type = INSERT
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
                    "handler_type": handler_type,
                }
                new_df = self._create_new_event(window, idx=idx, **kwargs)
                cur = self._modify_event(cur)
                window = pd.concat(
                    [raw_prev, new_df, cur, raw_next], 
                    axis=0, ignore_index=False, sort=False
                )   
            elif not shot.empty and shot.iloc[-1].result_name == "Unsuccessful":
                handler_type = INSERT
                # Not exist a specific event type for unsuccessful shot except for Block and Goal Miss.
                # So, insert a virtual "Goal Miss" event for unsuccessful shot which is not blocked.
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
                    "handler_type": handler_type,
                }
                new_df = self._create_new_event(window, idx=idx, **kwargs)
                cur = self._modify_event(cur)
                window = pd.concat(
                    [raw_prev, new_df, cur, raw_next], 
                    axis=0, ignore_index=False, sort=False
                )   
            elif not shot.empty and shot.iloc[-1].result_name == "Goal":
                # Shot (Goal) Action -> Post_Shot State -> Pass / Interception Action 이 등장하는 경우
                # self-loop (tackle)이 아닌 이벤트가 shot (goal) 이후에 등장했다는 것은 해당 이벤트는 Shot 이전에 발생한 경우
                # Received + Shot의 연속된 선수 행동 이전에, 공을 완전히 소유하기전에 다른 선수가 공에 개입한 경우로 추정
                # ex) If, Corner -> Pass Received -> Shot -> Clearance => Corner -> Clearance -> Pass Received -> Shot

                on_the_ball_before = valid_prev[valid_prev['type_name'].isin(ON_BALL_LIKE + RECEIVE_LIKE)]
                if not on_the_ball_before.empty:
                    handler_type= SWAP
                    prev_possession_like = valid_prev[
                        (valid_prev['type_name'].isin(POSSESSION_LIKE)) &
                        (valid_prev.index < on_the_ball_before.iloc[-1].name) & # on the ball 이벤트 이전의 이벤트만 고려
                        (valid_prev["player_id"] == on_the_ball_before.iloc[-1].player_id) # 선수도 동일해야 함
                    ]
                    
                    # on-ball 수행하는 선수의 소유권 
                    if not prev_possession_like.empty:
                        swap_idx = prev_possession_like.iloc[-1].name
                    else:
                        swap_idx = on_the_ball_before.iloc[-1].name
                    raw_prev.at[swap_idx, "handler_type"] = handler_type

                    kwargs = {
                        "time_seconds": self._impute_closest_previous_time(window, swap_idx),
                        "handler_type": handler_type,
                    }
                    cur = self._modify_event(cur, **kwargs)                 
                    window = pd.concat(
                        [raw_prev.loc[:swap_idx-1], cur, raw_prev.loc[swap_idx:], raw_next],
                        axis=0, ignore_index=False, sort=False
                    )
                
                    print(f"\n스왑 {idx}): {current_state}에서 득점 이후에 킥오프가 아닌 POSSESSION_LIKE 이벤트가 존재하므로, 득점 이전 (swap_idx = {swap_idx})으로 이동됩니다.\n{window[PRINT_COLS]}")
            else:   
                return window, handler_type
                raise ValueError(f"에러({idx}): {current_state}에서 Shot의 결과가 없습니다.\n{window[PRINT_COLS]}")
                return window, handler_type
        elif current_state == "in_possession":
            prev_possession_like = valid_prev[valid_prev['type_name'].isin(POSSESSION_LIKE)]
            prev_possession_like = prev_possession_like.iloc[-1]
            same_player = prev_possession_like.player_id == cur.player_id
            same_event = prev_possession_like.type_name == cur.type_name
            
            if same_event:
                #  Two same event shuld not be exist. (Pass -> Pass)
                handler_type = DELETE
                kwargs = {
                    "handler_type": handler_type,
                }
                cur = self._modify_event(cur, **kwargs)

                window = pd.concat(
                    [raw_prev, cur, raw_next],
                    axis=0, ignore_index=False, sort=False
                )

                print(f"\n삭제 ({idx}): {current_state}에서 이전 POSSESSION_LIKE 이벤트와 동일한 이벤트가 발생했습니다. 중복된 이벤트를 제거합니다.\n{window[PRINT_COLS]}")
            else: # different event type
                if same_player: # 같은 선수이면, 오직 gap 문제만 고려
                    far_enough = (prev_possession_like.end_x - cur.start_x)**2 + (prev_possession_like.end_y - cur.start_y)**2 >= self.GAP_THRESHOLD**2
                    if far_enough:
                        handler_type = INSERT
                        # ex) Pass Received -> Pass 간 gap이 3m 이내로 벌어진 경우
                        kwargs = {
                            "time_seconds": prev_possession_like.time_seconds,
                            "type_name": "Carry", # carry event 생성
                            "type_id": versa.actiontypes.index("Carry"),
                            "start_x": prev_possession_like.start_x, 
                            "start_y": prev_possession_like.start_y,
                            "end_x": cur.start_x,
                            "end_y": cur.start_y,
                            "handler_type": handler_type,
                        }
                        new_df = self._create_new_event(window, idx=idx, **kwargs)
                        cur = self._modify_event(cur)
                        window = pd.concat(
                            [raw_prev, new_df, cur, raw_next],
                            axis=0, ignore_index=False, sort=False
                        )
                        #print(f"\n생성({idx}): {current_state}에서 이전 POSSESSION_LIKE 이벤트와 동일한 선수가 {self.GAP_THRESHOLD} meter 이상 이동하여 다른 이벤트가 발생함.\n{window[PRINT_COLS]}")
                    else:
                        return window, handler_type
                        raise ValueError(f"에러({idx}): {current_state}에서 {cur.type_name}의 이동거리가 {self.GAP_THRESHOLD} meter 미만입니다.\n{window[PRINT_COLS]}")
                else:
                    # ex) Pass Received / Interception(Player 1) -> Pass(Player 2)의 경우
                    # In-possession 상태에서 소유권이 변경되는 액션이 생략된 경우 / Player 정보 오류
                    # 실제 영상을 분석한 결과, 후자의 경우만 등장하므로 Player 정보를 수정함
                    # 한계: 두 액션의 선수 정보 중, 어느 선수 정보를 기준으로 수정할지는 알 수 없으므로, 이전 소유한 액션 선수 정보를 기준으로 수정
                    if prev_possession_like.team_id != cur.team_id:
                        handler_type = INSERT
                        kwargs = {
                            "time_seconds": self._impute_closest_previous_time(window, idx),

                            "type_name": "Interception", # Interception 이벤트 생성
                            "type_id": versa.actiontypes.index("Interception"),

                            "start_x": prev_possession_like.start_x, 
                            "start_y": prev_possession_like.start_y,
                            "end_x": prev_possession_like.start_x,
                            "end_y": prev_possession_like.start_y,
                        }
                        new_df = self._create_new_event(window, idx=idx, **kwargs)
                        cur = self._modify_event(cur)
                        window = pd.concat(
                            [raw_prev, new_df, cur, raw_next],
                            axis=0, ignore_index=False, sort=False
                        )
                        
                        #print(f"\n생성({idx}): {current_state}에서 이전 {prev_possession_like.type_name} 이벤트의 팀과 현재 이벤트 ({cur.type_name})의 팀이 다르므로 Interception 이벤트가 생성됨.\n{window[PRINT_COLS]}")
                    else:
                        handler_type = MODIFY
                        kwargs = {
                            "player_id": prev_possession_like.player_id, # 이전 소유한 액션의 선수 정보로 수정
                            "handler_type": handler_type,
                        }
                        cur = self._modify_event(cur, **kwargs)

                        window = pd.concat(
                            [raw_prev, cur, raw_next],
                            axis=0, ignore_index=False, sort=False
                        )
                        #print(f"\n수정({idx}): {current_state}에서 이전 POSSESSION_LIKE 이벤트의 팀과 현재 이벤트의 팀이 동일하지만 선수 정보가 다릅니다. 선수 정보를 이전 POSSESSION_LIKE 이벤트의 선수 정보로 수정합니다.\n{window[PRINT_COLS]}")
        elif current_state == "set_piece":
            return self.remove_event_after_set_piece(current_state, window, idx)
        else:
            return window, handler_type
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
        raw_prev, valid_prev, cur, raw_next, valid_next = self._get_context(window, idx)

        # case1: 세트피스 관련 이벤트가 존재하지 않는 경우, 세트피스를 생성
        # ex) foul -> shot. 방송에 포착되지 않는 경우, 종종 세트피스가 생략되는 경우가 존재
        set_piece_like = valid_next[
            (valid_next["type_name"].isin(SETPIECE_LIKE)) &
            (valid_next["time_seconds"] - cur.time_seconds <= MARGIN_TIME_SECONDS)
        ]

        # case2: 경기가 중단된 경우, Recovery를 생성
        pause_like = valid_prev[
            (valid_prev["type_name"].isin(PAUSE_LIKE)) &
            (valid_prev["type_name"] != "Foul")
        ]
        
        if not pause_like.empty:
            # ex) pass received -> pause -> pass. 경기 중단 이후, 세트피스가 아닌 일반 패스가 발생하는 경우
            if cur.type_name in ON_BALL_LIKE:
                handler_type = INSERT
                # PAUSA -> ? -> on-ball (pass, shot...)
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
                    "handler_type": handler_type,
                }
                new_df = self._create_new_event(window, idx=idx, **kwargs)
                cur = self._modify_event(cur)
                window = pd.concat(
                    [raw_prev, new_df, cur, raw_next],
                    axis=0, ignore_index=False, sort=False
                )
                print(f"\n생성({idx}): {current_state}에서 Pause 이후 on-ball이 진행되므로 Recovery 이벤트를 생성한다.\n{window[PRINT_COLS]}")
            elif cur.type_name == "Pass Received":
                # ex) pass received -> pause -> pass received. 패스 리시브 이후, 경기 중단이 발생하고 다시 패스 리시브가 발생하는 경우, 중간에 recovery 이벤트 생성
                handler_type = MODIFY
                kwargs = {
                    "type_name": "Recovery",
                    "type_id": versa.actiontypes.index("Recovery"),
                    "result_name": "Successful",
                    "result_id": versa.results.index("Successful"),
                    "handler_type": handler_type,
                }
                cur = self._modify_event(cur, **kwargs)
 
                window = pd.concat(
                    [raw_prev, cur, raw_next],
                    axis=0, ignore_index=False, sort=False
                )
                handler_type = "Modify"
                print(f"\n수정({idx}): {current_state}에서 Pause 이후 Pass Received 이벤트가 발생하므로, Recovery 이벤트로 수정한다.\n{window[PRINT_COLS]}")
            else:
                handler_type = INSERT
                kwargs = {
                    "time_seconds": self._impute_closest_previous_time(window, idx),
                    
                    "team_id": np.nan,
                    "player_id": np.nan,
                    
                    "type_name": "Recovery",
                    "type_id": versa.actiontypes.index("Recovery"), 
                    "result_name": "Successful",
                    "result_id": versa.results.index("Successful"),
                    
                    "start_x": cur.start_x,
                    "start_y": cur.start_y,
                    "end_x": cur.start_x,
                    "end_y": cur.start_y,
                    "handler_type": handler_type,
                }
                new_df = self._create_new_event(window, idx=idx, **kwargs)
                cur = self._modify_event(cur)
                window = pd.concat(
                    [raw_prev, new_df, cur, raw_next],
                    axis=0, ignore_index=False, sort=False
                )
                print(f"\n생성({idx}): {current_state}에서 Pause 이후 이벤트가 발생하므로, Recovery 이벤트를 생성한다.\n{window[PRINT_COLS]}")
        else:
            # foul -> ? -> pass: 세트피스 이벤트가 생략된 경우, 세트피스 이벤트 생성
            if set_piece_like.empty:
                handler_type = INSERT
                
                if not valid_prev[valid_prev["type_name"] == "Foul"].empty:
                    foul_team_id = valid_prev[valid_prev["type_name"] == "Foul"].iloc[-1].team_id
                else:
                    foul_team_id = cur.team_id
                    
                foul_won_team_id = [team_id for team_id in self.team_ids if team_id != foul_team_id][0] # foul won
                next_possession_like = valid_next[valid_next['type_name'].isin(POSSESSION_LIKE)]
                
                kwargs = {
                    "original_event_id": f"{cur.original_event_id}_setpiece",
                    "team_id": foul_won_team_id,
                    "player_id": np.nan,
                    "type_name": "Pass_Freekick",
                    "type_id": versa.actiontypes.index("Pass_Freekick"),
                    "result_name": "Successful" if not next_possession_like.empty and next_possession_like.iloc[0].team_id == foul_won_team_id else "Unsuccessful",
                    "result_id": versa.results.index("Successful") if not next_possession_like.empty and next_possession_like.iloc[0].team_id == foul_won_team_id else versa.results.index("Unsuccessful"),
                    "start_x": cur.start_x, 
                    "start_y": cur.start_y,
                    "end_x": valid_next.iloc[0].start_x if not valid_next.empty else cur.start_x,
                    "end_y": valid_next.iloc[0].start_y if not valid_next.empty else cur.start_y,
                    "handler_type": handler_type,
                }
                new_df = self._create_new_event(window, idx=idx, **kwargs)
                cur = self._modify_event(cur)
                window = pd.concat(
                    [raw_prev, new_df, cur, raw_next],
                    axis=0, ignore_index=False, sort=False
                )
                print(f"\n생성 ({idx}): {current_state}에서 세트피스 관련 이벤트가 존재하지 않으므로, Pass_Freekick 이벤트를 생성한다.\n{window[PRINT_COLS]}")
            else:
                handler_type = DELETE
                kwargs = {
                    "handler_type": handler_type,
                }
                cur = self._modify_event(cur, **kwargs)
                window = pd.concat(
                    [raw_prev, cur, raw_next],
                    axis=0, ignore_index=False, sort=False
                )
                print(f"\n삭제 ({idx}): {current_state}에서 {cur.type_name}가 발생할 수 없다.\n{window[PRINT_COLS]}")

        return window, handler_type
    
    def handle_kick_off(self, window, idx):
        handler_type = None
        raw_prev, valid_prev, cur, raw_next, valid_next = self._get_context(window, idx)

        # find kick-off team
        if "Goal" in valid_prev["type_name"].values:
            goal = valid_prev[valid_prev["type_name"] == "Goal"].iloc[-1]
            kick_off_team_id = [team_id for team_id in self.team_ids if team_id != goal.team_id][0] # 득점팀이 아닌 팀이 킥오프
        elif "Own Goal" in valid_prev["type_name"].values:
            owngoal = valid_prev[valid_prev["type_name"] == "Own Goal"].iloc[-1]
            kick_off_team_id = [team_id for team_id in self.team_ids if team_id == owngoal.team_id][0] # 자책골 팀이 킥오프
        else:
            print(f"\n에러({idx}): kick-off 이전에 Goal or Own Goal이 존재해야 합니다.\n{window[PRINT_COLS]}")
            return window, handler_type

        next_pass_or_shot = valid_next[valid_next['type_name'].isin(["Pass", "Shot"])] # kick-off 상태에서 발생할 수 있는 액션은 Pass or Shot
        has_kick_off = (
                not next_pass_or_shot.empty and 
                (abs(next_pass_or_shot.iloc[0].start_x - versa.config.field_length // 2) < KICK_OFF_CIRCLE_RADIUS) and # 중앙에서 시작한 패스가 존재하는지
                (abs(next_pass_or_shot.iloc[0].start_y - versa.config.field_width // 2) < KICK_OFF_CIRCLE_RADIUS)      # 중앙에서 시작한 패스가 존재하는지
        )
        if not has_kick_off:
            handler_type = INSERT
            kwargs = {
                "time_seconds": self._impute_backward_from_current(window, idx), # kick-off 이전에 가까운 시간으로 보간

                "team_id": kick_off_team_id,
                "player_id": np.nan,

                "type_name": "Pass",
                "type_id": versa.actiontypes.index("Pass"),
                "result_name": "Successful",  # kick-off 패스는 항상 성공으로 간주
                "result_id": versa.results.index("Successful"),

                "start_x": versa.config.field_length // 2,
                "start_y": versa.config.field_width // 2,
                "end_x": valid_next.iloc[0].start_x if not valid_next.empty else np.nan,
                "end_y": valid_next.iloc[0].start_y if not valid_next.empty else np.nan,
                
                "handler_type": handler_type
            }
            new_df = self._create_new_event(window, idx=idx, **kwargs)
            cur = self._modify_event(cur)
            window = pd.concat(
                [raw_prev, new_df, cur, raw_next],
                axis=0, ignore_index=False, sort=False
            )
            print(f"\n생성 ({idx}): kick-off 상태에서 Kick-off Pass 이벤트 존재하지 않으므로 Pass 이벤트 생성한다.\n{window[PRINT_COLS]}")

        return window, handler_type
    