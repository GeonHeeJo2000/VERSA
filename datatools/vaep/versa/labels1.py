"""Implements the label tranformers of the Atomic-VAEP framework."""

import pandas as pd
from pandera.typing import DataFrame

import datatools.representation.versa as versa
from datatools.representation.versa.schema import LSDPSchema

N_SECONDS = 15
N_ACTIONS = 10

# n_seconds 내에 세트피스가 있을 때, 세트피스 이후부터 n_seconds를 label 계산
# n_seconds 내에 세트피스가 있는지 확인하고, 세트피스 이후부터 n_seconds를 계산하도록 로직을 추가하겠습니다.
# ex) pass(280) -> out(282) -> Throw-In(290) -> pass(292) -> pass(293) -> goal(294)
# 기존 방식: n_seconds = 10일 때, positive_label은 Throw-In(290)부터 10초 이내에 발생한 goal(294)까지
# 개선 방식: n_seconds = 10일 때, positive_label은 Pass(290-n_seconds) ~ goal(294)까지
set_piece_types = ["Pass_Freekick", "Shot_Freekick ", "Pass_Corner", "Shot_Corner", 
                    "Penalty Kick", "Throw-In", "Goal Kick"]  # 예시로 세트피스 이벤트 타입 정의

def scores_by_actions(actions: DataFrame[LSDPSchema], nr_actions: int = N_ACTIONS) -> pd.DataFrame:
    """Determine whether the team possessing the ball scored a goal within the next x actions.

    Parameters
    ----------
    actions : pd.DataFrame
        The actions of a game.
    nr_actions : int, default=10  # noqa: DAR103
        Number of actions after the current action to consider.

    Returns
    -------
    pd.DataFrame
        A dataframe with a column 'scores' and a row for each action set to
        True if a goal was scored by the team possessing the ball within the
        next x actions; otherwise False.
    """
    # merging goals, owngoals and team_ids
    goals = actions["type_id"] == versa.actiontypes.index("Goal")
    owngoals = actions["type_id"] == versa.actiontypes.index("Own Goal")

    y = pd.concat([goals, owngoals, actions["team_id"]], axis=1)
    y.columns = ["goal", "owngoal", "team_id"]

    # adding future results
    for i in range(1, nr_actions):
        for c in ["team_id", "goal", "owngoal"]:
            shifted = y[c].shift(-i)
            shifted[-i:] = y[c].iloc[len(y) - 1]
            y["%s+%d" % (c, i)] = shifted

    res = y["goal"]
    for i in range(1, nr_actions):
        gi = y["goal+%d" % i] & (y["team_id+%d" % i] == y["team_id"])
        ogi = y["owngoal+%d" % i] & (y["team_id+%d" % i] != y["team_id"])
        res = res | gi | ogi

    return pd.DataFrame(res, columns=["scores_by_actions"])

def concedes_by_actions(actions: DataFrame[LSDPSchema], nr_actions: int = N_ACTIONS) -> pd.DataFrame:
    """Determine whether the team possessing the ball conceded a goal within the next x actions.

    Parameters
    ----------
    actions : pd.DataFrame
        The actions of a game.
    nr_actions : int, default=10  # noqa: DAR103
        Number of actions after the current action to consider.

    Returns
    -------
    pd.DataFrame
        A dataframe with a column 'concedes' and a row for each action set to
        True if a goal was conceded by the team possessing the ball within the
        next x actions; otherwise False.
    """
    # merging goals, owngoals and team_ids
    goals = actions["type_id"] == versa.actiontypes.index("Goal")
    owngoals = actions["type_id"] == versa.actiontypes.index("Own Goal")

    y = pd.concat([goals, owngoals, actions["team_id"]], axis=1)
    y.columns = ["goal", "owngoal", "team_id"]

    # adding future results
    for i in range(1, nr_actions):
        for c in ["team_id", "goal", "owngoal"]:
            shifted = y[c].shift(-i)
            shifted[-i:] = y[c].iloc[len(y) - 1]
            y["%s+%d" % (c, i)] = shifted

    res = y["owngoal"]
    for i in range(1, nr_actions):
        gi = y["goal+%d" % i] & (y["team_id+%d" % i] != y["team_id"])
        ogi = y["owngoal+%d" % i] & (y["team_id+%d" % i] == y["team_id"])
        res = res | gi | ogi

    return pd.DataFrame(res, columns=["concedes_by_actions"])

def scores_by_seconds(actions: DataFrame[LSDPSchema], n_seconds: int = N_SECONDS) -> pd.DataFrame:
    """Determine whether the team possessing the ball scored a goal within the next x seconds.

    Parameters
    ----------
    actions : pd.DataFrame
        The actions of a game.
    nr_seconds : int, default=10  # noqa: DAR103
        Number of seconds after the current action to consider.

    Returns
    -------
    pd.DataFrame
        A dataframe with a column 'scores' and a row for each action set to
        True if a goal was scored by the team possessing the ball within the
        next x seconds; otherwise False.
    """
    # merging goals, owngoals and team_ids
    goal_action = actions[actions["type_id"] == versa.actiontypes.index("Goal")]
    owngoal_action = actions[actions["type_id"] == versa.actiontypes.index("Own Goal")]
    
    res = pd.Series([False] * len(actions))

    for idx, row in actions.iterrows():
        time = row["time_seconds"]
        period_id = row["period_id"]
        team_id = row["team_id"]

        if (idx+1 < len(actions)) and (actions.at[idx+1, "type_name"] in set_piece_types):
            time = actions.at[idx+1, "time_seconds"]

        goal_cond = (
            (goal_action["type_name"] == "Goal") &
            (goal_action["time_seconds"] <= (time + n_seconds)) & 
            (goal_action["time_seconds"] >= time) &
            (goal_action["period_id"] == period_id) &
            (goal_action["team_id"] == team_id) &
            (goal_action.index >= idx) # Event Stream순서를 조정하기 때문에 시간 정보만으로 label부여를 할 수 없음
        )  

        owngoal_cond = (
            (owngoal_action["type_name"] == "Own Goal") &
            (owngoal_action["time_seconds"] <= (time + n_seconds)) & 
            (owngoal_action["time_seconds"] >= time) &
            (owngoal_action["period_id"] == period_id) &
            (owngoal_action["team_id"] != team_id) &
            (owngoal_action.index >= idx) # Event Stream순서를 조정하기 때문에 시간 정보만으로 label부여를 할 수 없음
        )
        res[idx] = goal_cond.any() or owngoal_cond.any()

    return pd.DataFrame(res, columns=["scores_by_seconds"])

def concedes_by_seconds(actions: DataFrame[LSDPSchema], n_seconds: int = N_SECONDS) -> pd.DataFrame:
    """Determine whether the team possessing the ball scored a goal within the next x seconds.

    Parameters
    ----------
    actions : pd.DataFrame
        The actions of a game.
    nr_seconds : int, default=10  # noqa: DAR103
        Number of seconds after the current action to consider.

    Returns
    -------
    pd.DataFrame
        A dataframe with a column 'scores' and a row for each action set to
        True if a goal was scored by the team possessing the ball within the
        next x seconds; otherwise False.
    """
    # merging goals, owngoals and team_ids
    goal_action = actions[actions["type_id"] == versa.actiontypes.index("Goal")]
    owngoal_action = actions[actions["type_id"] == versa.actiontypes.index("Own Goal")]
    
    res = pd.Series([False] * len(actions))

    for idx, row in actions.iterrows():
        time = row["time_seconds"]
        period_id = row["period_id"]
        team_id = row["team_id"]

        if (idx+1 < len(actions)) and (actions.at[idx+1, "type_name"] in set_piece_types):
            time = actions.at[idx+1, "time_seconds"]

        goal_cond = (
            (goal_action["type_name"] == "Goal") &
            (goal_action["time_seconds"] <= (time + n_seconds)) & 
            (goal_action["time_seconds"] >= time) &
            (goal_action["period_id"] == period_id) &
            (goal_action["team_id"] != team_id) &
            (goal_action.index >= idx) # Event Stream순서를 조정하기 때문에 시간 정보만으로 label부여를 할 수 없음
        )  

        owngoal_cond = (
            (owngoal_action["type_name"] == "Own Goal") &
            (owngoal_action["time_seconds"] <= (time + n_seconds)) & 
            (owngoal_action["time_seconds"] >= time) &
            (owngoal_action["period_id"] == period_id) &
            (owngoal_action["team_id"] == team_id) &
            (owngoal_action.index >= idx) # Event Stream순서를 조정하기 때문에 시간 정보만으로 label부여를 할 수 없음
        )
        res[idx] = goal_cond.any() or owngoal_cond.any()

    return pd.DataFrame(res, columns=["concedes_by_seconds"])
