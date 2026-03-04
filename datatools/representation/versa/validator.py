import yaml
import numpy as np
import pandas as pd
from transitions import Machine

from .handler import ErrorHandler
from .condition import Condition
from .config import PRINT_COLS, SELF_LOOP_LIKE, SETPIECE_LIKE

# 대전제: State Machine은 현재의 Current State와 그 Attribute로 다음 State를 명확하게 예측 및 검증할 수 있다.
class Validator:
    def __init__(self, window_size = 5, yaml_file = "transitions.yaml"):
        """
        initialize the Validator with event data and state transition rules from a YAML file.

        Args:
            window_size (int): The size of the window to consider for state transitions.
            yaml_file (str): Path to the YAML file containing state transition rules.
        """
        self.MAX_RESOLVE_ATTEMPTS = 2
        self.window_size = window_size

        self.state_machine = None
        self.error_handler = ErrorHandler()
        self.condition = Condition()

        # Load state transition rules from YAML file
        with open(yaml_file, 'r') as file:
            self.rules = yaml.safe_load(file)

    def _initialize_state_machine(self):
        """
            initialize the state machine using the transitions library based on the loaded rules.

            state_machine: An instance of the Machine class from the transitions library.
                - triggers: action types (e.g., "Pass", "Shot", etc.)
                - source: current state (e.g., "in_possession", "in_transition", etc.)
                - dest: if trigger occurs in source state, transition to dest state
                - conditions: if trigger/source satisfy the condition, transition to dest state. if True, transition occurs. If False, transition does not occur.
        """
        states = self.rules["states"]

        transitions = [
            {
                "trigger": t["trigger"],
                "source": t["source"],
                "dest": t["dest"],
                "conditions": getattr(self.condition, t.get("conditions", "always_true"))
            }     
            for t in self.rules["transitions"]
        ]

        initial_state = self.rules["initial_state"]

        self.state_machine = Machine(
            states=states,
            transitions=transitions,
            initial=initial_state,
            auto_transitions=False  # 의도하지 않은 전이 방지
        )

        # print(f"Initialized state machine with initial state: {initial_state}")
        # print(self.state_machine.__dict__.keys())

    # sequence_id, df_errors 등 초기 변수 설정
    def _initialize_log(self):
        self.sequence_id = 0
        self.previous_team_in_possession = None
        self.df_errors = []

    def validate_sequence(self, df_events: pd.DataFrame):
        """
        Validate the sequence of events using the state machine and error handler.
        Args:
            df_events (pd.DataFrame): DataFrame containing event data with columns:
                ['game_id', 'original_event_id', 'action_id', 'period_id', 'time_seconds', 
                 'team_id', 'player_id', 'type_name', 'result_name', 'start_x', 'start_y', 
                 'end_x', 'end_y', 'dx', 'dy', 'pair_id'] 
            Note: 
                The event data should be grouped by 'period_id' before running the validation. 
                The state machine resets at each period boundary, since the end of one period 
                and the start of the next period represent distinct game contexts. 
                Example:
                    validate_sequence(events[events["period_id"] == 1].reset_index(drop=True))
                    validate_sequence(events[events["period_id"] == 2].reset_index(drop=True))
        """
        attempt = 0
        self._initialize_log()
        self._initialize_state_machine()
        
        df_events = df_events.reset_index(drop=True)

        # Set teams and players in ErrorHandler
        teams_ids = df_events["team_id"].unique().tolist()
        players_ids = df_events["player_id"].unique().tolist()
        self.error_handler.set_teams(teams_ids)
        self.error_handler.set_players(players_ids)

        # why use stack structure?: if generate or modify event, need to revalidate from current event
        idx_stack = list(df_events.index)[::-1] 
        while idx_stack:
            idx = idx_stack.pop()
            trigger = df_events.loc[idx, "type_name"]
            current_state = self.state_machine.state

            # create a window table
            min_window_idx, max_window_idx = max(0, idx-self.window_size), min(len(df_events), idx+self.window_size+1)
            window = df_events.loc[min_window_idx: max_window_idx]

            is_trigger = self.get_method("is_trigger", trigger)
            if is_trigger(window=window, idx=idx):
                to_trigger = self.get_method("to_trigger", trigger)
                to_trigger(window=window, idx=idx)
                attempt = 0
            else:
                # Detect potential errors
                #error_info = self.detect(trigger=trigger)
                #error_info["game_id"] = df_events.at[idx, "game_id"]
                #error_info["event_id"] = df_events.at[idx, "original_event_id"]
                #df_errors.extend([error_info])
                #continue

                # Try to handle the error with limited attempts
                if attempt <= self.MAX_RESOLVE_ATTEMPTS:
                    # Error Handler module
                    window, trigger, rollback_idx = self.handler(trigger=trigger, window=window, idx=idx)
                    attempt += 1
                else:
                    # Analyze unresolved errors after max attempts
                    self.analyze_errors(trigger=trigger, window=window, idx=idx)
                    rollback_idx = idx
                    attempt = 0

                # Update the main event DataFrame with the modified window
                df_events = pd.concat(
                    [df_events.loc[:min_window_idx-1], window, df_events.loc[max_window_idx+1:]], 
                    axis=0, ignore_index=False, sort=False
                ).reset_index(drop=True)
                
                idx_stack = list(df_events.index)[:rollback_idx:-1]   

            # 디버깅: 현재 이벤트의 상태 전이 결과 출력
            #print(f"Validated event idx: {idx}, trigger: {trigger}, from '{current_state}' to '{self.state_machine.state}\n{window[PRINT_COLS]}'")

            # 시퀀스 정의 규칙
            # 1. Kick-Off or Set-Piece (self-loop 제외) 상태로 전이되는 경우
            # 2. in-possession 상태(self-loop 제외)로 전이할 때, 직전 in-possession 상태의 team_id와 다른 경우
            if idx + 1 >= len(df_events):
                continue
            
            if current_state == "kick_off":
                self.sequence_id += 1
                self.previous_team_in_possession = df_events.at[idx, "team_id"]
            elif current_state == "set_piece" and df_events.at[idx, "type_name"] in SETPIECE_LIKE + ["Ball Received"]:
                self.sequence_id += 1
                self.previous_team_in_possession = df_events.at[idx, "team_id"]
            elif self.state_machine.state == "in_possession" and df_events.at[idx, "type_name"] not in SELF_LOOP_LIKE:
                if self.previous_team_in_possession != df_events.at[idx, "team_id"]:
                    self.sequence_id += 1
                    self.previous_team_in_possession = df_events.at[idx, "team_id"]
            else:
                pass
            
            df_events.at[idx, "sequence_id"] = self.sequence_id
            df_events.at[idx, "source_state"] = current_state
            df_events.at[idx, "target_state"] = self.state_machine.state

        df_events = df_events.reset_index(drop=True)
        df_events["action_id"] = range(len(df_events))

        df_errors = pd.DataFrame(self.df_errors, columns=["game_id", "event_id", "current_state", "original_event", "updated_event", "error", "next_state"])

        return df_events, df_errors
    
    def detect(self, trigger):
        """"
            이벤트 시퀀스를 수정하는 'handling' 과정 없이, 현재 상태(state)와 발생한 이벤트(trigger)만을 기반으로 다음 상태를 예측하여 잠재적 오류를 '탐지'하는 역할.

            ### 동작 원리
            1.  현재 상태에서 특정 이벤트(trigger)가 발생하는 것이 불가능하다면, 이를 오류로 기록.
            2.  오류를 수정하는 대신, 해당 이벤트가 발생 가능했을 '예상 상태(expected_state)'로 강제로 상태를 전이.
            3.  이 과정을 반복하며 각 이벤트가 올바르지 않은 상태에서 발생했는지 여부를 순차적으로 검사.
            
            예를 들어, 'in_transition' 상태에서 선수가 'Carry' 이벤트가 발생하면, 이는 불가능한 경우이므로 오류로 탐지한다. 
            이 후, 'Carry'가 가능한 상태인 'in_possession'으로 상태를 강제 변경하고 다음 이벤트 검증을 이어간다.

            ### 핵심적인 한계점
            'detect' 함수는 데이터를 수정하지 않기 때문에, 하나의 오류가 후속 이벤트들의 연쇄적인 오류 탐지로 이어질 수 있음.

            ### 'handler'와 'detect'의 차이 예시
            -   원본 데이터: 'in_transition' 상태에서 'Successful Tackle' 발생 후 'Pass' 발생
            -   문제 상황: 'Successful Tackle' 이후에는 볼 소유권을 가져오는 'Interception'과 같은 이벤트가 발생해야 'Pass'가 가능.

            -   'handler'의 처리 방식
                1.  'in_transition' 상태에서 발생한 'Tackle'을 오류로 인지하고, 'Interception' 이벤트를 생성. 'Successful Tackle' -> 'Interception' -> 'Pass' 순서로 이벤트를 재구성.
                2.  'Interception'으로 인해 상태가 'in_possession'으로 전이.
                3.  따라서 다음에 오는 'Pass'는 'in_possession' 상태에서 발생하므로 오류가 아닌 것으로 판단. (오류 1개 탐지: Tackle)

            -   'detect'의 처리 방식:
                1.  'in_transition' 상태에서 'Tackle'이 발생한 것을 보고 오류로 탐지.
                2.  'Interception'을 생성하지 않기 때문에, 상태가 'in_transition'으로 유지. ('Tackle'은 self-loop)
                3.  다음 이벤트인 'Pass'를 검사할 때, 현재 상태가 여전히 'in_transition'이므로 'Pass' 역시 불가능한 이벤트로 간주하여 오류로 탐지. (연쇄적으로 오류 2개 탐지: Tackle, Pass)

            결론적으로, 'detect'는 오류 수정 없이 잠재적인 문제 지점을 빠르게 식별하는 데 사용되지만, 'handler'가 해결할 수 있는 연쇄적인 거짓 양성(false positive) 오류를 보고할 수 있습니다.
        """

        #to_state = self.get_method("to_state", trigger)

        # 해당 state에서 trigger가 발생할 수 없기 때문에 해당 trigger가 작동했다고 가정하고 다음 state를 예측
        # ex) In-possession state에서 goal-kick이 발생하면 에러가 발생한다. 따라서 goal-kick이 발생했다고 가정하고 다음 state를 -> In-transition으로 이동
        if trigger in ["Pass Received", "Recovery", "Interception", "Carry", "Take-On", "Catch"]:
            # in_possession_cond: ball possession 상태에서 발생할 수 있는 이벤트가 발생한 경우, 에러가 발생하지 않도록 처리 -> in_possession 상태로 변경
            expected_state = "in_possession"
        elif trigger in ["Pass", "Cross", "Pass_Corner", "Pass_Freekick", "Goal Kick", "Throw-In"]:
            # in_transition_cond: 공이 이동하는 상태에서 발생할 수 있는 이벤트가 발생한 경우, 에러가 발생하지 않도록 처리 -> in_transition 상태로 변경
            expected_state = "in_transition"
        elif trigger in ["Clearance", "Block", "Intervention", "Parry", "Deflection", "Error", "Goal Post", "Goal Miss"]:
            # in_ball_neutral_cond: 공이 중립 상태에서 발생할 수 있는 이벤트가 발생한 경우, 에러가 발생하지 않도록 처리 -> in_ball_neutral 상태로 변경
            expected_state = "ball_neutral"
        elif trigger in ["Offside", "Foul"]:
            # in_setpiece_cond: 세트피스 상태에서 발생할 수 있는 이벤트가 발생한 경우, 에러가 발생하지 않도록 처리 -> in_setpiece 상태로 변경
            expected_state = "set_piece"
        elif trigger in ["Shot", "Shot_Freekick", "Penalty Kick", "Shot_Corner"]:
            # in_post_shot_cond: 슈팅 상태에서 발생할 수 있는 이벤트가 발생한 경우, 에러가 발생하지 않도록 처리 -> post_shot 상태로 변경
            expected_state = "post_shot"
        elif trigger in ["Goal", "Goal Conceded", "Own Goal"]:
            # in_kickoff_cond: 득점 상태에서 발생할 수 있는 이벤트가 발생한 경우, 에러가 발생하지 않도록 처리 -> kickoff 상태로 변경
            expected_state = "kick_off"
        elif trigger in ["Duel", "Tackle", "Aerial Clearance", "Defensive Line Support"]:
            # self-loop condition: 현재 상태를 유지
            expected_state = self.state_machine.state
        else:
            raise ValueError(f"Unknown trigger: {trigger}")

        error_info = {
            "game_id": None,
            "event_id": None,
            "current_state": self.state_machine.state,
            "original_event": trigger,
            "updated_event": None,
            "next_state": expected_state,
            "error": "Detected",
        }
        self.state_machine.state = expected_state

        return error_info
    
    def handler(self, trigger, window, idx):
        """
        현재 상태와 이벤트를 기반으로 조건을 평가하고, 오류 발생 시 해결 시도.
        최대 2번의 처리 시도를 통해 window를 수정하고 최종 결과를 반환.

        - 핵심 로직:
            1. 지정된 핸들러를 통해 window 수정을 시도.
            2. 수정된 window로 상태 전이가 가능한지 확인.
            3. 성공 시, 전이.
            4. 실패 시, 한 번 더 재시도 (swap, generate등 이유로 실패 가능).
            5. 최종 실패 시, 실패 원인(규칙 부재 vs 조건 불일치)을 분석하여 반환.

        - 주의 사항: 이 함수는 실제 상태 전이를 수행하지 않고, 가능성만 검사.
        """
        action_id = window.at[idx, "action_id"]
        default_error_info = {
            "game_id": window.at[idx, "game_id"],
            "event_id": window.at[idx, "original_event_id"],
            "current_state": self.state_machine.state,
            "original_event": trigger,
            "updated_event": None,
            "next_state": None,
            "error": None,
        }

        # 1. 오류 처리 핸들러 실행
        first_idx = window.index[0]
        handler = self.get_method("handler", trigger)
        # handler_type: Insert, Delete, Swap, Modify
        window, handler_type = handler(self.state_machine.state, window, idx)

        # 2. 핸들러 적용 후 정보 업데이트
        window.index = range(first_idx, first_idx + len(window))

        if handler_type == "Delete":
            rollback_idx = idx - 1 if idx - 1 >= first_idx else first_idx

            if idx in window.index:
                updated_trigger = window.at[idx, "type_name"]
                is_trigger = self.get_method("is_trigger", updated_trigger)
                if is_trigger(window=window, idx=idx):
                    possible_transitions = self.state_machine.get_transitions(trigger=updated_trigger, source=self.state_machine.state)
                    self.df_errors.append({**default_error_info,
                        "updated_event": updated_trigger,
                        "next_state": possible_transitions[0].dest,
                        "error": f"Resolved on attempt by Deletion",
                    })
            else:
                updated_trigger = None
                self.df_errors.append({**default_error_info,
                    "updated_event": updated_trigger,
                    "next_state": None,
                    "error": f"Resolved on attempt by Deletion",
                })
        elif handler_type == "Swap":
            updated_trigger = window.at[idx, "type_name"] 
            self.df_errors.append({**default_error_info,
                "updated_event": updated_trigger,
                "next_state": self.state_machine.state,
                "error": f"Resolved on attempt by Swap",
            })
            # [Swap & Rollback]
            # 이벤트 순서가 변경(Swap)되어 idx번째 이벤트가 더 앞쪽인 swap_idx로 이동한 경우, 
            # 이동한 위치의 바로 직전 이벤트(rollback_idx)를 이후 상태로 Rollback함.
            # ex) Clearance(rollback_idx) -> Recovery(swap_idx) -> Block(idx)   
            # Recovery <-> Block 순서가 바뀌었으므로, Clearance -> Block -> Recovery 순서로 재배치 이후 Block 부터 다시 상태 검증하므로 Clearance 이벤트 직후로 상태로 Rollback
            if window[window["action_id"] == action_id].index[0] < idx:
                swap_idx = window[window["action_id"] == action_id].index[0]
                rollback_idx = swap_idx - 1 if swap_idx - 1 >= first_idx else first_idx
                _ = self.detect(trigger=window.at[rollback_idx, "type_name"])
                updated_trigger = window.at[swap_idx, "type_name"]
            else:
                rollback_idx = idx - 1 if idx - 1 >= first_idx else first_idx
                updated_trigger = window.at[idx, "type_name"]


            is_trigger = self.get_method("is_trigger", updated_trigger)
            if is_trigger(window=window, idx=idx):
                possible_transitions = self.state_machine.get_transitions(trigger=updated_trigger, source=self.state_machine.state)
                self.df_errors.append({**default_error_info,
                    "updated_event": updated_trigger,
                    "next_state": possible_transitions[0].dest,
                    "error": f"Resolved on attempt by Swap",
                })
        elif handler_type in ["Insert", "Modify"]:
            rollback_idx = idx - 1 if idx - 1 >= first_idx else first_idx

            # 4. 성공 시: 해결 정보 생성 후 즉시 반환
            updated_trigger = window.at[idx, "type_name"] 
            is_trigger = self.get_method("is_trigger", updated_trigger)
            if is_trigger(window=window, idx=idx):
                possible_transitions = self.state_machine.get_transitions(trigger=updated_trigger, source=self.state_machine.state)
                self.df_errors.append({**default_error_info,
                    "updated_event": updated_trigger,
                    "next_state": possible_transitions[0].dest,
                    "error": f"Resolved on attempt by {handler_type}",
                })
        else:
            # 핸들러가 아무런 동작을 하지 않은 경우
            rollback_idx = idx
            updated_trigger = None

        return window, updated_trigger, rollback_idx

    def analyze_errors(self, trigger, window, idx):
        # 최종 실패 시: 루프가 끝난 후 실패 원인 분석
        # get_transitions: 조건과 상관없이 정의된 규칙이 있는지 확인
        default_error_info = {
            "game_id": window.at[idx, "game_id"],
            "event_id": window.at[idx, "original_event_id"],
            "current_state": self.state_machine.state,
            "original_event": trigger,
            "updated_event": None,
            "next_state": None,
            "error": None,
        }

        possible_transitions = self.state_machine.get_transitions(trigger=trigger, source=self.state_machine.state)
        if not possible_transitions:
            # 실패 원인 1: 현재 상태에서 해당 트리거로의 전환 규칙 자체가 존재하지 않음
            next_state = None
            _ = self.detect(trigger=trigger)
            error_type = "Not exist next state"
        else:
            # 실패 원인 2: 전환 규칙은 있지만, 조건(condition)을 만족하지 못함
            next_state = possible_transitions[0].dest
            _ = self.detect(trigger=trigger)
            error_type = "Condition mismatch"

        self.df_errors.append({**default_error_info,
            "updated_event": trigger,
            "next_state": next_state,
            "error": f"Unresolved by {error_type}",
        })

    def get_method(self, method_type, trigger):
        """
            Machine 객체는 초기화 시점에 정의된 상태(states)와 전환(transitions) 규칙에 따라
            다음과 같은 유용한 메서드들을 자동으로 생성하여 모델(Machine 객체 자신 또는 지정된 모델)에 주입한다.
            
            1. <TRIGGER_NAME>(): 상태 전이를 '시도'하는 메서드
                - example: Pass(), Recovery()
                - description: 현재 상태에서 해당 트리거를 실행. 조건(conditions)을 만족하면
                상태를 변경하고 True, 실패 시 MachineError 반환.
            
            2. may_<TRIGGER_NAME>(): 상태 변경 없이 전이 '가능성'만 확인하는 메서드
                - example: may_Pass(), may_Recovery()
                - description: 현재 상태에서 해당 트리거의 실행 가능 여부를 검사.
                가능하면 True, 불가능하면 False를 반환.
            
            3. is_<STATE_NAME>(): 현재 상태를 '확인'하는 메서드
                - example: is_in_possession(), is_in_transition()
                - description: 객체의 현재 상태가 특정 상태인지 여부를 검사.
                맞으면 True, 아니면 False를 반환합니다.

            4. to_<STATE_NAME>(): 특정 상태로 '강제' 변경하는 메서드 (추가 정보)
                - example: to_in_possession(), to_in_transition()
                - description: 조건이나 콜백을 무시하고 즉시 상태를 변경.

            5. check_<TRIGGER_NAME>(): 전이가 불가능할 때 호출되는 '핸들러' 메서드 (추가 정보)
                - example: check_Pass(), check_Recovery()
                - description: 상태 전이가 실패할 때 호출되는 메서드로, 오류를 해결한 데이터 프레임을 반환.

        Args:
            method_type (str): 가져올 메서드의 종류. ('is_trigger', 'to_trigger', 'is_state', 'to_state', 'handler') 중 하나.
            trigger_name (str, optional): 'trigger' 또는 'may' 타입을 위한 트리거 이름.
            state_name (str, optional): 'is' 또는 'to' 타입을 위한 상태 이름.

        Returns:
            function or None: 찾아낸 메서드. 존재하지 않으면 None을 반환합니다.
        """
        method_dicts = {
            'is_trigger': f"may_{trigger}",
            'to_trigger': trigger,
            'is_state': f"is_{self.state_machine.state}",
            'to_state': f"to_{self.state_machine.state}",
            # handler function don't use "-" or " " in the method name, so replace them with "_"
            'handler': f"check_{trigger.replace('-', '_').replace(' ', '_')}"
        }
        
        if method_type == "handler": # hander function exist independently in ErrorHandler class
            method = getattr(self.error_handler, method_dicts[method_type], None)
        else:
            method = getattr(self.state_machine, method_dicts[method_type], None)

        if method is None:
            print(f"state: {self.state_machine.state}, trigger: {trigger}, method_type: {method_type}")
            raise ValueError(f"Method '{method_dicts[method_type]}' not found.")
        
        return method