from pydantic import BaseModel, field_validator
from pyparsing import Optional
from fastapi import HTTPException


class GraphBase(BaseModel):
    x_axis: str
    y_axis: str
    z_axis: Optional[str] = None


class GraphCreate(GraphBase):
    z_axis: Optional[str] = None
    graph_type: str = "2d"

    @field_validator('graph_type')
    @classmethod
    def validate_type(cls, v: str):
        allowed = ['2d', '3d', 'scatter', 'line', 'bar']
        if v.lower() not in allowed:
            raise ValueError(f"Invalid graph type. Choose from: {allowed}")
        return v.lower()


class GraphUpdate(BaseModel):
    x_axis: Optional[str] = None
    y_axis: Optional[str] = None
    z_axis: Optional[str] = None
    graph_type: Optional[str] = None


class GraphResponse(GraphBase):
    id: int
    graph_type: str
    z_axis: Optional[str]

    class Config:
        from_attributes = True


def validate_dataframe_cols(df, schema: GraphCreate):
    missing_cols = []

    if schema.x_axis not in df.columns:
        missing_cols.append(schema.x_axis)

    if schema.y_axis not in df.columns:
        missing_cols.append(schema.y_axis)

    if schema.graph_type == "3d" and schema.z_axis:
        if schema.z_axis not in df.columns:
            missing_cols.append(schema.z_axis)

    if missing_cols:
        raise HTTPException(
            status_code=422,
            detail=f"Columns {missing_cols} not found in file"
        )
    return True