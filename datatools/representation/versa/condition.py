import pandas as pd
from .config import PRINT_COLS, SETPIECE_LIKE, SHOT_LIKE, PASS_LIKE, POSSESSION_LIKE

class Condition:
    """
        if the condition is satisfied, the state machine can transition to the next state.
    """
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
    
    # ----미래 이벤트 조건----
    def is_next_event(self, window, idx, type_names):
        prev, cur, next = self._get_context(window, idx)

        return next.empty or any(next.iloc[0]['type_name'] == t for t in type_names) # 경기가 종료되거나 다음 이벤트가 발생해야함

    def is_next_interception(self, window, idx):
        return self.is_next_event(window, idx, ["Interception"])

    def is_next_intervention(self, window, idx):
        return self.is_next_event(window, idx, ["Intervention"])

    def is_next_possession_gain(self, window, idx):
        return self.is_next_event(window, idx, ["Recovery"])

    def is_next_loose_ball(self, window, idx):
        return self.is_next_event(window, idx, ["Deflection", "Block", "Hit"])

    def is_next_foul(self, window, idx):
        return self.is_next_event(window, idx, ["Foul", "Foul Won"])
    
    def is_next_setpiece(self, window, idx):
        return self.is_next_event(window, idx, SETPIECE_LIKE)

    def is_next_catch(self, window, idx):
        return self.is_next_event(window, idx, ["Catch"])
    
    def is_next_parry(self, window, idx):   
        return self.is_next_event(window, idx, ["Parry"])
    
    # ----현재 이벤트 조건----
    def is_failed_tackle(self, window, idx):
        prev, cur, next = self._get_context(window, idx)

        return (cur.type_name == "Tackle") and (cur.result_name == "Unsuccessful")
    
    def is_prev_goal(self, window, idx): 
        """
        득점 이후 항의가 발생한 경우 예외 처리
        """
        prev, cur, next = self._get_context(window, idx)

        return "Goal" in prev["type_name"].values
    
    def is_blocked_shot(self, window, idx):
        prev, cur, next = self._get_context(window, idx)

        shot = prev[prev["type_name"].isin(SHOT_LIKE)]
        return (not shot.empty) and (shot.result_name == "Blocked")

    def is_failed(self, window, idx):
        prev, cur, next = self._get_context(window, idx)

        return cur.result_name == "Unsuccessful"
    
    def is_goalkeeper_condition(self, window, idx):
        prev, cur, next = self._get_context(window, idx)

        # 골키퍼가 Defensive Line Support 이후에 공을 터치하는 경우
        same_player = (
            not next.empty and
            (cur.player_id == next.iloc[0].player_id)
        )
        regain_possession_conds = (
            not next.empty and
            same_player and
            (
                (next.iloc[0].type_name in ["Interception", "Intervention", "Pass Received", "Recovery"]) or
                (next.iloc[0].type_name in ["Tackle"] and next.iloc[0].result_name == "Successful")
            )
        )
        return (
            self.is_failed(window, idx) or
            self.is_next_setpiece(window, idx) or
            self.is_next_catch(window, idx) or
            self.is_next_parry(window, idx) or
            regain_possession_conds or
            self.is_next_loose_ball(window, idx) or
            self.is_next_foul(window, idx) # 태클이 성공했지만 (태클한 선수가) 반칙을 당하는 경우
        )
    
    def is_intended_receiver(self, window, idx):
        """
            패스가 성공했을 때 기록하는 Intended Receiver가 실제로 패스를 받은 선수인지 확인
            패스가 실패한 경우, Intended Receiver가 기록되지 않기 때문에 고려 하지 않음
        """
        prev, cur, next = self._get_context(window, idx)

        prev_pass_like = prev[prev["type_name"].isin(PASS_LIKE)].iloc[-1]

        successful_pass_cond = (
            (prev_pass_like.result_name == "Successful") and
            (prev_pass_like.relative_id == cur.original_event_id)
        )
        
        failed_pass_cond = prev_pass_like.result_name == "Unsuccessful"

        return successful_pass_cond or failed_pass_cond
    
    def is_intended_pass(self, window, idx):
        """
            패스가 성공했다면, Received 이벤트가 반드시 존재해야함
        """
        prev, cur, next = self._get_context(window, idx)

        successful_pass_cond = (
            (cur.result_name == "Successful") and
            (
                (next["original_event_id"] == cur.original_event_id) and
                (next["type_name"] == "Pass Received")
            )
        )
        failed_pass_cond = cur.result_name == "Unsuccessful"
        return successful_pass_cond or failed_pass_cond

    def is_within_3m_gap(self, window, idx):
        """
            if the player in possession performs an attacking action (pass, cross, clearance, carry, take-on, shot), the distance from the previous event must be within 3 meters.
            if the distance is greater than 3 meters, it is assumed that a dribble (carry) action has been omitted.

            The attacking actions mentioned above all occur in the In-possession state, so only the distance from the previous action (e.g, Pass Received, Recovery...) that is likely to have possession of the ball is calculated.
        """
        prev, cur, next = self._get_context(window, idx)

        # not possession change: Duel, Tackle, Aerial Clearance, Defensive Line Support, Hit
        prev_possession_like = prev[prev["type_name"].isin(POSSESSION_LIKE)]

        same_player = (not prev_possession_like.empty) and (prev_possession_like.iloc[-1].player_id == cur.player_id)
        # within_3m 과 거리를 계산할 때, start 위치를 기준으로 하는 이유?: 
        # possession_like는 carry를 제외하고 시작 위치과 끝 위치가 동일한데, carry의 경우 시작 위치과의 거리가 3m 이상 벌어지면 새롭게 carruy를 생성해야하기 때문임.
        # pass received -> pass의 경우, pass receive의 시작 위치이든 끝 위치이든 pass과의 거리는 동일하지만
        # carry -> pass의 경우, carry의 끝 위치와의 계산이 아닌 시작 위치와의 거리 계산이 필요함.
        within_3m = (not prev_possession_like.empty) and ((prev_possession_like.iloc[-1].end_x - cur.start_x)**2 + (prev_possession_like.iloc[-1].end_y - cur.start_y)**2 < 3**2)
        return (
            prev_possession_like.empty or # prev_possession_like is empty: kick-off situation, pause after goal, etc.
            not same_player or            # different player between prev_possession_like and cur
            (same_player and within_3m)   # same player and within 3m gap
        )

    def is_carry_in_possession(self, window, idx):
        """
            case1: if a carry (dribble) action occurs, it is only considered a dribble if the distance moved is greater than 3 meters.
            case2: if an attacking action (pass, cross, clearance, take-on, shot) occurs, the distance from the previous event must be greater than 3 meters to account for a dribble (carry) action that may have been omitted.
        """
        prev, cur, next = self._get_context(window, idx)
        within_3m = (cur.end_x - cur.start_x)**2 + (cur.end_y - cur.start_y)**2 >= 3**2

        return within_3m and self.is_within_3m_gap(window, idx)

    def is_recovery_in_transition(self, window, idx):
        """
            in-transition 상태에서 Recovery가 발생하는 경우, intended_receiver가 아닌 팀원이 공을 잡는 상황만 가능함
            만약, 상대팀이 공을 잡는 경우 Recovery가 아닌 Interception으로 기록되어야 함
        """
        prev, cur, next = self._get_context(window, idx)

        pass_like = prev[prev["type_name"].isin(PASS_LIKE)]

        same_team_cond = (
            (not pass_like.empty) and
            (pass_like.iloc[-1].result_name == "Unsuccessful") and
            (pass_like.iloc[-1].team_id == cur.team_id)
        ) 

        return same_team_cond

    # ----tackle의 조건 세분화----
    def is_tackle_in_transition(self, window, idx):
        return (
            self.is_failed_tackle(window, idx) or
            self.is_next_interception(window, idx) or
            self.is_next_intervention(window, idx) or
            self.is_next_loose_ball(window, idx) or # 태클한 선수의 몸에 부딪히는 경우
            self.is_next_foul(window, idx) # 태클이 성공했지만 (태클한 선수가) 반칙을 당하는 경우
        )
    
    def is_tackle_in_posession(self, window, idx):
        return (
            self.is_failed_tackle(window, idx) or
            self.is_next_interception(window, idx) or
            self.is_next_intervention(window, idx) or
            self.is_next_foul(window, idx) # 태클이 성공했지만 (태클한 선수가) 반칙을 당하는 경우
        )
    
    def is_tackle_ball_neutral(self, window, idx):
        return (
            self.is_failed_tackle(window, idx) or
            self.is_next_interception(window, idx) or
            self.is_next_intervention(window, idx) or
            self.is_next_possession_gain(window, idx) or
            self.is_next_foul(window, idx) # 태클이 성공했지만 (태클한 선수가) 반칙을 당하는 경우
        )

    def is_tackle_post_shot(self, window, idx):
        return (
            self.is_failed_tackle(window, idx) or
            self.is_next_loose_ball(window, idx) or
            self.is_next_foul(window, idx) # 태클이 성공했지만 (태클한 선수가) 반칙을 당하는 경우
        )
    
    def always_true(self, window, idx):
        return True 

    # 절대 등장해서는 안되는 이벤트: Goal Conceded
    def always_false(self, window, idx):
        return False