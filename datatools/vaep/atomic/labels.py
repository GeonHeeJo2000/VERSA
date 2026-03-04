"""Implements the label tranformers of the Atomic-VAEP framework."""
import pandas as pd
from pandera.typing import DataFrame

import datatools.representation.atomic.config as atomicspadl
from datatools.representation.atomic import AtomicSPADLSchema

N_SECONDS = 15
N_ACTIONS = 10

set_piece_types = ["corner", "freekick", "freekick_crossed", "freekick_short ", "shot_freekick", "corner_crossed", "corner_short", 
                    "shot_penalty", "throw_in", "goalkick"]  # 예시로 세트피스 이벤트 타입 정의


def scores_by_actions(actions: DataFrame[AtomicSPADLSchema], nr_actions: int = N_ACTIONS) -> pd.DataFrame:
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
    goals = actions["type_id"] == atomicspadl.actiontypes.index("goal")
    owngoals = actions["type_id"] == atomicspadl.actiontypes.index("owngoal")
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

def concedes_by_actions(actions: DataFrame[AtomicSPADLSchema], nr_actions: int = N_ACTIONS) -> pd.DataFrame:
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
    goals = actions["type_id"] == atomicspadl.actiontypes.index("goal")
    owngoals = actions["type_id"] == atomicspadl.actiontypes.index("owngoal")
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

def scores_by_seconds(actions: DataFrame[AtomicSPADLSchema], n_seconds: int = N_SECONDS) -> pd.DataFrame:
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
    goal_idx = actions[actions["type_id"] == atomicspadl.actiontypes.index("goal")].index
    owngoal_idx = actions[actions["type_id"] == atomicspadl.actiontypes.index("owngoal")].index

    res = pd.Series([False] * len(actions))
    for idx in goal_idx:
        time = actions.at[idx, "time_seconds"]
        period_id = actions.at[idx, "period_id"]
        team_id = actions.at[idx, "team_id"]
        
        # n_seconds 내에 세트피스가 있는지 확인(소유권 여부과 상관없음)
        set_piece_within_n_seconds = (
              (actions["type_name"].isin(set_piece_types)) &
              (actions["time_seconds"] >= (time - n_seconds)) & 
              (actions["time_seconds"] <= time) &
              (actions["period_id"] == period_id) &
              (actions.index <= idx) 
        )  

        # pandas.Series.diff(int, default 1): Periods to shift for calculating difference
        additional_time = actions["time_seconds"].diff().fillna(0).loc[set_piece_within_n_seconds].sum() if any(set_piece_within_n_seconds) else 0
        additional_n_seconds = n_seconds + additional_time

        goal_cond = (
            (actions["time_seconds"] >= (time - additional_n_seconds)) & 
            (actions["time_seconds"] <= time) &
            (actions["period_id"] == period_id) &
            (actions["team_id"] == team_id) &
            (actions.index <= idx) # Event Stream순서를 조정하기 때문에 시간 정보만으로 label부여를 할 수 없음
        )  
        res = res | goal_cond

    for idx in owngoal_idx:
        time = actions.at[idx, "time_seconds"]
        period_id = actions.at[idx, "period_id"]
        team_id = actions.at[idx, "team_id"]

        # n_seconds 내에 세트피스가 있는지 확인(소유권 여부과 상관없음)
        set_piece_within_n_seconds = (
              (actions["type_name"].isin(set_piece_types)) &
              (actions["time_seconds"] >= (time - n_seconds)) & 
              (actions["time_seconds"] <= time) &
              (actions["period_id"] == period_id) &
              (actions.index <= idx) 
        )  

        # pandas.Series.diff(int, default 1): Periods to shift for calculating difference
        additional_time = actions["time_seconds"].diff().fillna(0).loc[set_piece_within_n_seconds].sum() if any(set_piece_within_n_seconds) else 0
        additional_n_seconds = n_seconds + additional_time

        owngoal_cond = (
            (actions["time_seconds"] >= (time - additional_n_seconds)) & 
            (actions["time_seconds"] <= time) &
            (actions["period_id"] == period_id) &
            (actions["team_id"] != team_id) &
            (actions.index <= idx) # Event Stream순서를 조정하기 때문에 시간 정보만으로 label부여를 할 수 없음
        )
        res = res | owngoal_cond


    return pd.DataFrame(res, columns=["scores_by_seconds"])

def concedes_by_seconds(actions: DataFrame[AtomicSPADLSchema], n_seconds: int = N_SECONDS) -> pd.DataFrame:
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
    goal_idx = actions[actions["type_id"] == atomicspadl.actiontypes.index("goal")].index
    owngoal_idx = actions[actions["type_id"] == atomicspadl.actiontypes.index("owngoal")].index

    res = pd.Series([False] * len(actions))
    for idx in goal_idx:
        time = actions.at[idx, "time_seconds"]
        period_id = actions.at[idx, "period_id"]
        team_id = actions.at[idx, "team_id"]
        
        # n_seconds 내에 세트피스가 있는지 확인(소유권 여부과 상관없음)
        set_piece_within_n_seconds = (
              (actions["type_name"].isin(set_piece_types)) &
              (actions["time_seconds"] >= (time - n_seconds)) & 
              (actions["time_seconds"] <= time) &
              (actions["period_id"] == period_id) &
              (actions.index <= idx) 
        )  

        # pandas.Series.diff(int, default 1): Periods to shift for calculating difference
        additional_time = actions["time_seconds"].diff().fillna(0).loc[set_piece_within_n_seconds].sum() if any(set_piece_within_n_seconds) else 0
        additional_n_seconds = n_seconds + additional_time

        goal_cond = (
            (actions["time_seconds"] >= (time - additional_n_seconds)) & 
            (actions["time_seconds"] <= time) &
            (actions["period_id"] == period_id) &
            (actions["team_id"] != team_id) &
            (actions.index <= idx) # Event Stream순서를 조정하기 때문에 시간 정보만으로 label부여를 할 수 없음
        )  

        res = res | goal_cond

    for idx in owngoal_idx:
        time = actions.at[idx, "time_seconds"]
        period_id = actions.at[idx, "period_id"]
        team_id = actions.at[idx, "team_id"]

        # n_seconds 내에 세트피스가 있는지 확인(소유권 여부과 상관없음)
        set_piece_within_n_seconds = (
              (actions["type_name"].isin(set_piece_types)) &
              (actions["time_seconds"] >= (time - n_seconds)) & 
              (actions["time_seconds"] <= time) &
              (actions["period_id"] == period_id) &
              (actions.index <= idx) 
        )  

        # pandas.Series.diff(int, default 1): Periods to shift for calculating difference
        additional_time = actions["time_seconds"].diff().fillna(0).loc[set_piece_within_n_seconds].sum() if any(set_piece_within_n_seconds) else 0
        additional_n_seconds = n_seconds + additional_time

        owngoal_cond = (
            (actions["time_seconds"] >= (time - additional_n_seconds)) & 
            (actions["time_seconds"] <= time) &
            (actions["period_id"] == period_id) &
            (actions["team_id"] == team_id) &
            (actions.index <= idx) # Event Stream순서를 조정하기 때문에 시간 정보만으로 label부여를 할 수 없음
        )
        res = res | owngoal_cond

    return pd.DataFrame(res, columns=["concedes_by_seconds"])

def goal_from_shot(actions: DataFrame[AtomicSPADLSchema]) -> pd.DataFrame:
    """Determine whether a goal was scored from the current action.

    This label can be use to train an xG model.

    Parameters
    ----------
    actions : pd.DataFrame
        The actions of a game.

    Returns
    -------
    pd.DataFrame
        A dataframe with a column 'goal' and a row for each action set to
        True if a goal was scored from the current action; otherwise False.
    """
    goals = (actions["type_id"] == atomicspadl.actiontypes.index("shot")) & (
        actions["type_id"].shift(-1) == atomicspadl.actiontypes.index("goal")
    )

    return pd.DataFrame(goals.rename("goal"))
