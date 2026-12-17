"""Shared helpers for the case-trend charts."""
from typing import List

from ..models import Prediction


def attach_predictions(regency_id: int, trend: List[dict]) -> List[dict]:
    """Add the stored prediction for each month of an actual-case trend as item['pred'].

    Lets the charts draw the predicted line over the months that also have actual
    cases (predicted vs actual). Months without a stored prediction get None.
    """
    preds = {(p.year, p.month): p.predicted_cases
             for p in Prediction.query.filter_by(regency_id=regency_id).all()}
    for item in trend:
        y, m = (int(x) for x in item['month'].split('-'))
        v = preds.get((y, m))
        item['pred'] = round(float(v), 1) if v is not None else None
    return trend
