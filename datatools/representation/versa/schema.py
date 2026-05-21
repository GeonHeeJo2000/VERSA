"""Schema for SPADL actions."""

from typing import Any, Optional

import pandera as pa
from pandera.typing import Series

from . import config as versaconfig


class VERSASchema(pa.SchemaModel):
    """Definition of a VERSA dataframe."""

    game_id: Series[Any] = pa.Field()
    original_event_id: Series[Any] = pa.Field(nullable=True)
    action_id: Series[int] = pa.Field()
    period_id: Series[int] = pa.Field(ge=1, le=5)
    
    time_seconds: Series[float] = pa.Field(ge=0) # Seconds since the start of the period.
    relative_time_seconds: Series[float] = pa.Field(ge=0) # Seconds since the end of the period.
    
    team_id: Series[int] = pa.Field()
    player_id: Series[int] = pa.Field()
    
    relative_event_id: Series[int] = pa.Field() # 
    relative_team_id: Series[int] = pa.Field()
    relative_player_id: Series[int] = pa.Field()

    start_x: Series[float] = pa.Field(ge=0, le=versaconfig.field_length)
    start_y: Series[float] = pa.Field(ge=0, le=versaconfig.field_width)
    end_x: Series[float] = pa.Field(ge=0, le=versaconfig.field_length)
    end_y: Series[float] = pa.Field(ge=0, le=versaconfig.field_width)
    
    type_id: Series[int] = pa.Field(isin=versaconfig.actiontypes_df().type_id)
    type_name: Optional[Series[str]] = pa.Field(isin=versaconfig.actiontypes_df().type_name)
    
    result_id: Series[int] = pa.Field(isin=versaconfig.results_df().result_id)
    result_name: Optional[Series[str]] = pa.Field(isin=versaconfig.results_df().result_name)
    

    class Config:  # noqa: D106
        strict = True
        coerce = True
