"""Configuration of the LSDP.

Attributes
----------
field_length : float
    The length of a pitch (in meters).
field_width : float
    The width of a pitch (in meters).
bodyparts : list(str)
    The bodyparts used in the LSDP.
results : list(str)
    The action results used in the LSDP.
actiontypes : list(str)
    The action types used in the LSDP.

"""

import pandas as pd  # type: ignore
import datatools.representation.spadl.config as _spadl

field_length = _spadl.field_length
field_width = _spadl.field_width

KICK_OFF_CIRCLE_RADIUS = 3
MARGIN_TIME_SECONDS = 1e-3
HEIGHT_POST = 2.5
TOUCH_LINE_LENGTH = 105
GOAL_LINE_LENGTH = 68

LEFT_POST = 0.449 * GOAL_LINE_LENGTH # convert ratio to meter
RIGHT_POST = 0.551 * GOAL_LINE_LENGTH # convert ratio to meter
CENTER_POST = (LEFT_POST+RIGHT_POST) / 2

RAW = "Raw"
DELETE = "Delete"
INSERT = "Insert"
MODIFY = "Modify"
SWAP = "Swap"

actions = [
    "Pass_Freekick", "Shot_Freekick", "Pass_Corner", "Shot_Corner", "Penalty Kick", "Throw-In", "Goal Kick",
    "Own Goal", "Goal", "Out", "Goal Miss",
    "Tackle", "Intervention", "Interception", "Block",
    "Pass Received", "Recovery", "Catch", "Parry",
    "Error", "Carry", "Take-On", "Foul", 
    "Shot", "Clearance", "Pass", "Cross", "Pause"
]
priority_map = {
    "Pass_Freekick": 0,
    "Shot_Freekick": 0,
    "Pass_Corner": 0,
    "Shot_Corner": 0,
    "Penalty Kick": 0,
    "Throw-In": 0,
    "Goal Kick": 0,

    "Own Goal": 0,
    "Goal": 0,
    "Goal Conceded": 0,

    "Out": 0,
    "Goal Post": 0,
    "Goal Miss": 0,

    "Defensive Line Support": 1,
    "Aerial Clearance": 1,

    "Duel": 2,

    "Tackle": 3,

    "Intervention": 4,
    "Interception": 4,
    "Block": 4,

    "Pass Received": 5,
    "Cross Received": 5, # TODO: Pass Received로 통합
    "Ball Received": 5,  # TODO: Recovery로 통합
    "Recovery": 5, 

    # TODO: Catch, Parry의 우선순위를 왜 0으로 했는지 확인 필요
    # Defensive Line Support, Aerial Clearance 보다 우선순위가 낮아야 할 듯
    "Catch": 6,
    "Parry": 6,
    
    "Foul Won": 6,
    "Error": 6, # 상대의 압박을 받지 않는 상황에서 선수가 볼 소유권을 잃는 경우, 공을 통제하지 못하여 루즈볼 상황을 만드는 경우,또는 공과 접촉하려 시도했으나 접촉에 실패한 모든 경우
    "Carry": 6,

    "Take-On": 6,
    "Shot": 6,
    "Clearance": 6,

    "Foul": 6,
    "Foul_Throw": 6,    # TODO: Foul로 통합
    "Handball_Foul": 6, # TODO: Foul로 통합

    "Deflection": 6,
    "Offside": 6,
    "Hit": 6,  # TODO: Deflection로 통합
    "Pass": 6,
    "Cross": 6,

    "Pause": 7, # 공이 플레이 중지된 경우
}

SETPIECE_LIKE = [
    "Pass_Freekick", "Pass_Corner", "Throw-In", 
    "Shot_Freekick", "Shot_Corner", "Penalty Kick", 
    "Goal Kick"
]

PAUSE_LIKE = [
    "Pause"
]

SHOT_LIKE = [
    "Shot", "Shot_Freekick", "Penalty Kick",
]

PASS_LIKE = [
    "Pass", "Cross", "Throw-In",
    "Pass_Freekick", "Pass_Corner", "Goal Kick"
]

POSSESSION_LIKE = [
    "Pass Received", "Interception", 
    "Recovery", "Catch",
    "Carry", "Take-On"
]

ON_BALL_LIKE = [
    "Pass", "Cross", "Carry",
    "Take-On", "Clearance", "Shot",
]

RECEIVE_LIKE = [
    "Pass Received", "Recovery"
]

SELF_LOOP_LIKE = [
    "Defensive Line Support", "Aerial Clearance", "Tackle", "Duel"
]

EXIST_END_LOC_LIKE = [
    "Carry", "Clearance", "Shot", 
    "Pass", "Cross"
]

PRINT_COLS = [
    "game_id", "original_event_id", "action_id",
    #"original_event_id",
    "period_id",  "time_seconds", 
    "team_id", "player_id", 
    'start_x', 'start_y',
    "end_x", "end_y", 
    "type_name", "result_name", 
    # "handler_type",
    # "relative_player_id", "relative_event_id",
    # "relative_time_seconds",
    #"source_state", "target_state",
    # "reactor_player_id", "reactor_team_id",
    # "pair_id"
]

actiontypes: list[str] = actions #list(priority_map.keys())
def actiontypes_df() -> pd.DataFrame:
    """Return a dataframe with the type id and type name of each SPADL action type.

    Returns
    -------
    pd.DataFrame
        The 'type_id' and 'type_name' of each SPADL action type.
    """
   
    return pd.DataFrame(list(enumerate(actiontypes)), columns=["type_id", "type_name"])

results: list[str] = [
    "Successful", "Unsuccessful", 
    "Offside", # special case for pass
    "Yellow_Card", "Second_Yellow_Card", "Direct_Red_Card", # special case for foul
    "Goal", "Blocked", "Goal Miss" # special case for shot
]
def results_df() -> pd.DataFrame:
    """Return a dataframe with the result id and result name of each SPADL action result.

    Returns
    -------
    pd.DataFrame
        The 'result_id' and 'result_name' of each SPADL action result.
    """
    return pd.DataFrame(list(enumerate(results)), columns=["result_id", "result_name"])

simplify_versa_map = {
    ("Pass_Freekick", "*"): "Freekick",
    ("Shot_Freekick", "*"): "Freekick",
    ("Pass_Corner", "*"): "Corner",
    ("Shot_Corner", "*"): "Corner",
    ("Penalty Kick", "*"): "Penalty Kick",
    ("Throw-In", "*"): "Throw-In",
    ("Goal Kick", "*"): "Goal Kick",

    ("Pass", "*") : "Pass",
    ("Cross", "*") : "Cross",
    
    ("Catch", "*"): "Catch",
    ("Parry", "*"): "Parry",

    ("Own Goal", "*"): "Own Goal",
    ("Goal", "*"): "Goal",
    ("Out", "*"): "Out",

    #("Goal Post", "*"): "Delete",
    ("Goal Miss", "*"): "Goal Miss", #"Delete",

    #("Defensive Line Support", "*"): "Delete",
    #("Aerial Clearance", "*"): "Delete",

    #("Duel", "*"): "Delete",
    ("Intervention", "*"): "Intervention", #"Delete",
    ("Tackle", "*"): "Tackle",
    ("Interception", "*"): "Interception",

    ("Pass Received", "*"): "Received",
    #("Ball Received", "*"): "Ball Received",
    ("Recovery", "*"): "Recovery",

    ("Error", "*"): "Error",
    ("Carry", "*"): "Carry",

    ("Take-On", "*"): "Take-On",

    ("Shot", "*"): "Shot",

    ("Clearance", "*"): "Clearance",

    ("Foul", "*"): "Foul",
    # ("Foul_Throw", "*"): "Foul",
    # ("Handball_Foul", "*"): "Foul",

    #("Offside", "*"): "Offside",

    ("Block", "*"): "Block", #"Delete",
    #("Deflection", "*"): "Delete",
    # ("Hit", "*"): "Delete",

    ("Pause", "*"): "Delete"
}

# set은 중복된 원소를 제거할 때 사용하지만, 순서를 보장하지 않기 때문에, 
# 최초 등장 순서를 유지하면서 중복만 제거하기 위해 dict.fromkeys() 사용
simply_actiontypes = ["Freekick", "Corner", "Penalty Kick", "Throw-In", 
                      "Goal Kick", "Pass", "Cross", "Catch", "Parry",
                      "Own Goal", "Goal", "Out", "Goal Miss", 
                      "Intervention", "Tackle", "Interception",
                        "Received", "Recovery", "Error", "Carry", "Take-On", "Shot",
                         "Clearance", "Foul", "Block", "Delete"]
# simply_actiontypes = list(dict.fromkeys(v for v in simplify_versa_map.values()))
def simply_actiontypes_df() -> pd.DataFrame:
    """Return a dataframe with the type id and type name of each SPADL action type.

    Returns
    -------
    pd.DataFrame
        The 'type_id' and 'type_name' of each SPADL action type.
    """
    return pd.DataFrame(list(enumerate(simply_actiontypes)), columns=["type_id", "type_name"])


# wyscout & statsbomb same league id

# wyscout
wyscout_competition_id, wyscout_season_id = 28, 10078 # laliga, world cup
wyscout_game_id = [
    2565554, 2565559, 2565577, 2565580, 
    2565592, 2565603, 2565615, 2565626, 
    2565629, 2565647, 2565653, 2565658, 
    2565672, 2565681, 2565692, 2565704, 
    2565711, 2565718, 2565737, 2565740, 
    2565754, 2565759, 2565777, 2565781, 
    2565791, 2565807, 2565817, 2565830, 
    2565845, 2565856, 2565858, 2565874, 
    2565889, 2565907, 2565884, 2565922
]
# games = games[
#     ((games.competition_id==wyscout_competition_id) & (games.season_id==wyscout_season_id)) |
#     (games.game_id.isin(wyscout_game_id))
# ].reset_index(drop=True)
# print(games)

# statsbomb
#games = games[
#    ((games.competition_id == 43) & (games.season_id == 3)) |
#    ((games.competition_id == 11) & (games.season_id == 1))
#].reset_index(drop=True)