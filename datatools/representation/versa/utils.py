import sys
import io
from typing import cast
from pandera.typing import DataFrame

import datatools.representation.versa as versa
from datatools.representation.versa.schema import VERSASchema

def add_names(actions: DataFrame[VERSASchema]) -> DataFrame[VERSASchema]:
    """Add the type name, result name and bodypart name to a SPADL dataframe.

    Parameters
    ----------
    actions : pd.DataFrame
        A VERSA dataframe.

    Returns
    -------
    pd.DataFrame
        The original dataframe with a 'type_name' appended.
    """
    return cast(
        DataFrame[VERSASchema],
        actions.drop(columns=["type_name"], errors="ignore")
        .merge(versa.actiontypes_df(), how="left")
        .set_index(actions.index),
    )

def add_simplified_names(actions: DataFrame[VERSASchema]) -> DataFrame[VERSASchema]:
    """Add the type name, result name and bodypart name to a SPADL dataframe.

    Parameters
    ----------
    actions : pd.DataFrame
        A Simplified VERSA dataframe.

    Returns
    -------
    pd.DataFrame
        The original dataframe with a 'type_name' appended.
    """

    return cast(
        DataFrame[VERSASchema],
        actions.drop(columns=["type_name"], errors="ignore")
        .merge(versa.simply_actiontypes_df(), how="left")
        .set_index(actions.index),
    )

def play_left_to_right(
    actions: DataFrame[VERSASchema], home_team_id: int
) -> DataFrame[VERSASchema]:
    """Perform all action in the same playing direction.

    This changes the start and end location of each action, such that all actions
    are performed as if the team that executes the action plays from left to
    right.

    Parameters
    ----------
    actions : pd.DataFrame
        The SPADL actins of a game.
    home_team_id : int
        The ID of the home team.

    Returns
    -------
    list(pd.DataFrame)
        All actions performed left to right.

    See Also
    --------
    socceraction.vaep.features.play_left_to_right : For transforming gamestates.
    """
    ltr_actions = actions.copy()
    away_idx = actions.team_id != home_team_id
    for col in ["start_x", "end_x"]:
        ltr_actions.loc[away_idx, col] = versa.config.field_length - actions[away_idx][col].values
    for col in ["start_y", "end_y"]:
        ltr_actions.loc[away_idx, col] = versa.config.field_width - actions[away_idx][col].values
    return ltr_actions

# 이전 / 이후 이벤트의 범위를 파라미터로 제공하여 해당 범위 내 이벤트들을 출력하도록 수정
def get_surrounding_bepro_events(events, events_ids: list, prev_range: int = 2, next_range: int = 2) -> None:
    """특정 액션 타입 이름에 해당하는 이벤트와 그 이전 및 이후 이벤트들을 출력합니다.

    Parameters
    ----------
    events : pd.DataFrame
        SPADL 형식의 이벤트 데이터프레임.
    prev_range : int
        출력할 이전 이벤트의 개수 (기본값: 2).
    next_range : int
        출력할 이후 이벤트의 개수 (기본값: 2).

    Returns
    -------
    None
        콘솔에 이벤트 정보를 출력합니다.
    """
    idx = events[events["event_id"].isin(events_ids)].index.to_list()
    prev_idx = [max(i - j, 0) for i in idx for j in range(1, prev_range + 1)]
    next_idx = [min(i + j, len(events)) for i in idx for j in range(1, next_range + 1)]

    cols = ['game_id', 'event_id', 'period_id', 'team_id', 
            'player_id', 'event_time', 'x', 'y',
            'event_types', 'relative_event', 'reactor_team_id', 'reactor_player_id', 'pair_id']
    return events.loc[sorted(list(set(prev_idx + idx + next_idx)))][cols]

# 이전 / 이후 이벤트의 범위를 파라미터로 제공하여 해당 범위 내 이벤트들을 출력하도록 수정
def get_surrounding_statsbomb_events(events, events_ids: list, prev_range: int = 2, next_range: int = 2) -> None:
    """특정 액션 타입 이름에 해당하는 이벤트와 그 이전 및 이후 이벤트들을 출력합니다.

    Parameters
    ----------
    events : pd.DataFrame
        SPADL 형식의 이벤트 데이터프레임.
    prev_range : int
        출력할 이전 이벤트의 개수 (기본값: 2).
    next_range : int
        출력할 이후 이벤트의 개수 (기본값: 2).

    Returns
    -------
    None
        콘솔에 이벤트 정보를 출력합니다.
    """
    
    idx = events[events["event_id"].isin(events_ids)].index.to_list()
    prev_idx = [max(i - j, 0) for i in idx for j in range(1, prev_range + 1)]
    next_idx = [min(i + j, len(events)) for i in idx for j in range(1, next_range + 1)]

    cols = ['game_id', 'event_id', 'period_id', 'team_id', 
            'player_id', 'type', 'index', 
            'timestamp', 'minute', 'related_events', 'extra', 'location']
    return events.loc[sorted(list(set(prev_idx + idx + next_idx)))][cols]

def logging_print(func):
    """
        함수 실행 중 발생하는 모든 print를 파일에 저장하는 데코레이터
    """
    def wrapper(*args, **kwargs):
        log_filename = f"{func.__name__}_printlog.txt"
        original_stdout = sys.stdout  # 원래 stdout 저장
        sys.stdout = io.StringIO()    # 임시 버퍼로 출력 캡처

        try:
            result = func(*args, **kwargs)
            output = sys.stdout.getvalue()  # print 내용 가져오기
        finally:
            sys.stdout = original_stdout    # stdout 복원

        print(output)
        with open(log_filename, "w", encoding="utf-8") as f:
            f.write(output)

        return result
    return wrapper