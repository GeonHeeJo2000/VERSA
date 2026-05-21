import pandas as pd
from .config import PRINT_COLS, SETPIECE_LIKE, SHOT_LIKE, PASS_LIKE, POSSESSION_LIKE, ON_BALL_LIKE, DELETE

GAP_THRESHOLD = 5 # 3 meters

class Condition:
    """
        if the condition is satisfied, the state machine can transition to the next state.
    """
    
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

        return valid_prev, cur, valid_next
        #return raw_prev, cur, raw_next
    
    # def is_goalkeeper_condition(self, window, idx):
    #     prev, cur, next = self._get_context(window, idx)

    #     # 골키퍼가 Defensive Line Support 이후에 공을 터치하는 경우
    #     same_player = (
    #         not next.empty and
    #         (cur.player_id == next.iloc[0].player_id)
    #     )
    #     regain_possession_conds = (
    #         not next.empty and
    #         same_player and
    #         (
    #             (next.iloc[0].type_name in ["Interception", "Intervention", "Pass Received", "Recovery"]) or
    #             (next.iloc[0].type_name in ["Tackle"] and next.iloc[0].result_name == "Successful")
    #         )
    #     )
    #     return (
    #         self.is_failed(window, idx) or
    #         regain_possession_conds or
    #         self.is_next_event(window, idx, ["Catch", "Parry", "Block", "Foul"] + SETPIECE_LIKE)
    #     )
    
    def is_intended_receiver(self, window, idx):
        """
            if the pass is successful, check if the intended receiver is the actual receiver.
            if the pass is unsuccessful, the intended receiver is not recorded, so it is not considered
        """
        valid_prev, cur, valid_next = self._get_context(window, idx)
        prev_pass_like = valid_prev[valid_prev["type_name"].isin(PASS_LIKE)]
        
        if prev_pass_like.empty:
            return False # always exist pass-like event.
        else:
            prev_pass_like = prev_pass_like.iloc[-1]

        successful_pass_cond = (
            (prev_pass_like.result_name == "Successful") and
            (prev_pass_like.relative_event_id == cur.original_event_id)
        )
        failed_pass_cond = prev_pass_like.result_name == "Unsuccessful"

        return successful_pass_cond or failed_pass_cond
    
    def is_not_intended_pass(self, window, idx):
        """
            in-transition 상태에서 Recovery가 발생하는 경우, intended_receiver가 아닌 팀원이 공을 잡는 상황만 가능함
            만약, 상대팀이 공을 잡는 경우 Recovery가 아닌 Interception으로 기록되어야 함
        """
        valid_prev, cur, valid_next = self._get_context(window, idx)
        prev_pass_like = valid_prev[valid_prev["type_name"].isin(PASS_LIKE)]
        
        if prev_pass_like.empty:
            return True # can't exist pass-like event.
        else:
            prev_pass_like = prev_pass_like.iloc[-1]

        same_team_cond = (
            (prev_pass_like.result_name == "Unsuccessful") and
            (prev_pass_like.team_id == cur.team_id)
        ) 

        return same_team_cond

    def is_valid_attacking_gap(self, window, idx):
        """
            if the player in possession performs an attacking action (pass, cross, clearance, carry, take-on, shot), the distance from the previous event must be within 3 meters.
            if the distance is greater than 3 meters, it is assumed that a dribble (carry) action has been omitted.

            The attacking actions mentioned above all occur in the In-possession state, so only the distance from the previous action (e.g, Pass Received, Recovery...) that is likely to have possession of the ball is calculated.
        """
        valid_prev, cur, _ = self._get_context(window, idx)

        prev_possession_like = valid_prev[valid_prev["type_name"].isin(POSSESSION_LIKE)]
        if prev_possession_like.empty:
            return True 
        else:
            prev_possession_like = prev_possession_like.iloc[-1]
        
        if prev_possession_like.type_name == "Catch":
            return True # 골키퍼가 공을 잡은 이후에는 위치와 상관없이 공격 행동이 가능하다고 가정
        
        gap = (prev_possession_like.end_x - cur.start_x)**2 + (prev_possession_like.end_y - cur.start_y)**2
        within_3m = (
            (not prev_possession_like.empty) and 
            (gap < GAP_THRESHOLD**2)
        )
        
        return prev_possession_like.empty or within_3m

    def is_valid_defensive_gap(self, window, idx):
        """
            if the player in possession performs an attacking action (pass, cross, clearance, carry, take-on, shot), the distance from the previous event must be within 3 meters.
            if the distance is greater than 3 meters, it is assumed that a dribble (carry) action has been omitted.

            The attacking actions mentioned above all occur in the In-possession state, so only the distance from the previous action (e.g, Pass Received, Recovery...) that is likely to have possession of the ball is calculated.
        """
        valid_prev, cur, _ = self._get_context(window, idx)

        prev_possession_like = valid_prev[valid_prev["type_name"].isin(POSSESSION_LIKE + ON_BALL_LIKE)]
        if prev_possession_like.empty:
            return True 
        else:
            prev_possession_like = prev_possession_like.iloc[-1]
            
        if prev_possession_like.type_name == "Catch":
            return True # 골키퍼가 공을 잡은 이후에는 위치와 상관없이 수비 행동이 가능하다고 가정
        
        gap = (prev_possession_like.end_x - cur.start_x)**2 + (prev_possession_like.end_y - cur.start_y)**2
        within_3m = (
            (not prev_possession_like.empty) and 
            (gap < GAP_THRESHOLD**2)
        )
        
        return prev_possession_like.empty or within_3m
    
    def is_valid_carry_gap(self, window, idx):
        """
            Carry distance should be beyond 3 meters
            if the less than 3 meters, it is assumed that a carry action has been omitted (removed carry).
        """
        _, cur, _ = self._get_context(window, idx)  
        
        gap = (cur.end_x - cur.start_x) ** 2 + (cur.end_y - cur.start_y) ** 2
        beyond_3m = gap >= GAP_THRESHOLD**2
        
        return beyond_3m

    def is_valid_same_player(self, window, idx):
        """
            if the current event is a possession-like action, the player performing the action should be the same as the player of the previous possession-like action, unless the previous event is a duel, tackle, aerial clearance, defensive line support, or hit.
        """
        valid_prev, cur, _ = self._get_context(window, idx)

        prev_possession_like = valid_prev[valid_prev["type_name"].isin(POSSESSION_LIKE)]
        same_player = (not prev_possession_like.empty) and (prev_possession_like.iloc[-1].player_id == cur.player_id)

        return prev_possession_like.empty or same_player          

    def is_valid_different_player(self, window, idx):
        """
            if the current event is a possession-like action, the player performing the action should be different from the player of the previous possession-like action, unless the previous event is a duel, tackle, aerial clearance, defensive line support, or hit.
        """
        valid_prev, cur, _ = self._get_context(window, idx)

        prev_possession_like = valid_prev[valid_prev["type_name"].isin(POSSESSION_LIKE)]
        different_player = (not prev_possession_like.empty) and (prev_possession_like.iloc[-1].player_id != cur.player_id)

        return prev_possession_like.empty or different_player
    
    def is_carry_in_possession(self, window, idx):
        """
            if previous possession-like action is a carry or take-on, two consecutive player must be different.
        """
        valid_prev, cur, _ = self._get_context(window, idx)

        prev_possession_like = valid_prev[valid_prev["type_name"].isin(POSSESSION_LIKE)]
        if prev_possession_like.empty:
            return True 
        
        # same_event_cond = (
        #     (prev_possession_like.iloc[-1].type_name == cur.type_name) and
        #     (prev_possession_like.iloc[-1].player_id != cur.player_id)
        # ) # Carry ->  Carry, Take-On -> Take-On can't allow same player.
        different_event_cond = (
            (prev_possession_like.iloc[-1].type_name != cur.type_name) and
            (prev_possession_like.iloc[-1].player_id == cur.player_id)
        ) # Carry -> Take-On, Take-On -> Carry can't
        return different_event_cond


    # ----tackle의 조건 세분화----
    def is_failed_tackle(self, window, idx):
        _, cur, _ = self._get_context(window, idx)

        return (cur.type_name == "Tackle") and (cur.result_name == "Unsuccessful")

    def is_next_event(self, window, idx, type_names: list, require_same_player: bool):
        _, cur, valid_next = self._get_context(window, idx)

        if valid_next.empty:
            return True 
        else:
            valid_next = valid_next.iloc[0]

        if require_same_player:
            return any((valid_next['type_name'] == t) & (valid_next["player_id"] == cur.player_id) for t in type_names)

        return any(valid_next['type_name'] == t for t in type_names) 

    def is_tackle_in_transition(self, window, idx):
        return (
            self.is_failed_tackle(window, idx) or
            
            # Interception, Intervention: Successful tackle intentionally.
            # Foul: Unsuccessful tackle.
            # Block: Unintentional tackle
            self.is_next_event(window, idx, type_names = ["Interception", "Intervention"], require_same_player=True) or
            self.is_next_event(window, idx, type_names = ["Foul", "Block"], require_same_player=False)
        )

    def is_tackle_in_posession(self, window, idx):
        return (
            self.is_failed_tackle(window, idx) or

            # Interception, Intervention: Successful tackle intentionally.
            # Foul: Unsuccessful tackle.
            # Block: Not existing in in-possession state.
            self.is_next_event(window, idx, type_names = ["Interception", "Intervention"], require_same_player=True) or
            self.is_next_event(window, idx, type_names = ["Foul"], require_same_player=False)
        )
    
    def is_tackle_ball_neutral(self, window, idx):
        return (
            self.is_failed_tackle(window, idx) or

            # Interception, Intervention: Successful tackle intentionally.
            # Foul: Unsuccessful tackle.
            # Block: Not existing in ball-neutral state.
            # Recovery: Unintentional tackle.
            self.is_next_event(window, idx, type_names = ["Interception", "Intervention"], require_same_player=True) or
            self.is_next_event(window, idx, type_names = ["Foul", "Recovery"], require_same_player=False) or
            self.is_next_event(window, idx, type_names = ["Catch"], require_same_player=False)
        )

    def is_tackle_post_shot(self, window, idx):
        return (
            self.is_failed_tackle(window, idx) or
            self.is_next_event(window, idx, type_names = ["Block", "Foul"], require_same_player=False)
        )
                 
    def always_true(self, window, idx):
        return True 

    def always_false(self, window, idx):
        return False