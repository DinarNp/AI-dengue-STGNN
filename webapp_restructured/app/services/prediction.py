"""
Prediction Service
Generates dengue predictions with the active STGNN ensemble (app/services/stgnn_engine.py).

The model predicts all regencies jointly from the previous months of cases, climate
and NDVI of every regency. For a month without reported cases, the saved prediction
for that month is used instead, so months can be predicted one after another.
"""
import math
import pandas as pd
import numpy as np
from datetime import datetime
from typing import Dict, List, Optional, Tuple

from . import stgnn_engine
from ..models import db, Regency, DengueCase, ClimateData, NDVIData, Prediction, ModelVersion

PREDICTION_AVAILABLE = stgnn_engine.engine_available()

# months of history passed to the model: 4 input months + 4 for the case lag features,
# plus a margin for the rolling statistics
HISTORY_MONTHS = 16
MIN_HISTORY_MONTHS = 8


def _shift(year: int, month: int, k: int) -> Tuple[int, int]:
    i = year * 12 + (month - 1) + k
    return i // 12, i % 12 + 1


class PredictionService:
    """Service for generating dengue predictions using the STGNN ensemble"""

    def __init__(self, config):
        self.config = config
        self.model = None
        self.model_version = None
        self.load_error = None
        self.load_active_model()

    def load_active_model(self):
        """Load the active model from the database."""
        self.model, self.model_version, self.load_error = None, None, None
        active = ModelVersion.query.filter_by(is_active=True).first()
        if not active:
            self.load_error = 'No active model'
            return False
        if not PREDICTION_AVAILABLE:
            self.load_error = 'STGNN modules not available'
            return False
        try:
            self.model = stgnn_engine.EngineModel(active.model_file)
            self.model_version = active.version_name
            print(f"Loaded model: {active.version_name}")
            return True
        except Exception as e:
            self.load_error = f'Cannot load {active.version_name}: {e}'
            print(self.load_error)
            return False

    # ------------------------------------------------------------ history
    def _month_values(self, regency: Regency, year: int, month: int) -> Tuple[Optional[dict], Optional[str]]:
        """Cases, climate and NDVI of one regency-month, with the documented fallbacks."""
        period = f"{year}-{month:02d}"
        dengue = DengueCase.query.filter_by(regency_id=regency.id, year=year, month=month).first()
        if dengue is not None:
            cases = float(dengue.cases)
        else:
            pred = Prediction.query.filter_by(regency_id=regency.id, year=year, month=month).first()
            if pred is None:
                return None, (f"Missing dengue data for {regency.name} {period}. Generate the prediction "
                              "for that month first, or enter the actual case data.")
            cases = float(pred.predicted_cases)

        # Climate and NDVI: same month of the previous year when the month is missing
        climate = (ClimateData.query.filter_by(regency_id=regency.id, year=year, month=month).first()
                   or ClimateData.query.filter_by(regency_id=regency.id, year=year - 1, month=month).first())
        if climate is None:
            return None, f"Missing climate data for {regency.name} {period} (and no previous-year fallback)."
        ndvi = (NDVIData.query.filter_by(regency_id=regency.id, year=year, month=month).first()
                or NDVIData.query.filter_by(regency_id=regency.id, year=year - 1, month=month).first())
        if ndvi is None:
            return None, f"Missing NDVI data for {regency.name} {period} (and no previous-year fallback)."

        clim = {c: getattr(climate, c) for c in self.CLIMATE_FIELDS}
        for c, v in clim.items():
            if v is None:  # e.g. cloud cover, which NASA POWER publishes later
                clim[c] = self._climatology(regency.id, month, c)

        return {
            'Year': year, 'Month': month, 'Region': regency.name,
            'Latitude': regency.latitude, 'Longitude': regency.longitude,
            'Cases': cases, 'NDVI': ndvi.ndvi_value,
            'Cloud_Cover': clim['cloud_cover'], 'Humidity': clim['humidity'],
            'Precipitation_Total': clim['precipitation_total'],
            'Temperature_Min': clim['temperature_min'], 'Temperature_Max': clim['temperature_max'],
            'Temperature_Avg': clim['temperature_avg'], 'Pressure': clim['pressure'],
            'Wind_Speed': clim['wind_speed'], 'Wind_Direction': clim['wind_direction'],
        }, None

    CLIMATE_FIELDS = ('cloud_cover', 'humidity', 'precipitation_total', 'temperature_min', 'temperature_max',
                      'temperature_avg', 'pressure', 'wind_speed', 'wind_direction')

    def _climatology(self, regency_id: int, month: int, field: str) -> Optional[float]:
        """Mean of a climate field for this regency and calendar month over all stored years."""
        col = getattr(ClimateData, field)
        v = db.session.query(db.func.avg(col)).filter(
            ClimateData.regency_id == regency_id, ClimateData.month == month, col.isnot(None)).scalar()
        return None if v is None else float(v)

    def prepare_history(self, year: int, month: int) -> Tuple[Optional[pd.DataFrame], Optional[str]]:
        """Monthly frame of all model regencies for the months before (year, month).

        Uses up to HISTORY_MONTHS months; stops early at the first month that is missing
        for any regency, as long as MIN_HISTORY_MONTHS are available.
        """
        regencies = {r.name: r for r in Regency.query.all()}
        missing = [n for n in self.model.regions if n not in regencies]
        if missing:
            return None, f"Model regions not in the database: {missing}"
        rows = []
        for k in range(1, HISTORY_MONTHS + 1):
            y, m = _shift(year, month, -k)
            month_rows, error = [], None
            for name in self.model.regions:
                values, error = self._month_values(regencies[name], y, m)
                if values is None:
                    break
                month_rows.append(values)
            if error:
                if k - 1 >= MIN_HISTORY_MONTHS:
                    break
                return None, error
            rows.extend(month_rows)
        return pd.DataFrame(rows), None

    # ------------------------------------------------------------ predictions
    def predict_all_regencies(self, year: int, month: int) -> Dict:
        """Predict (year, month) for every regency the model covers and save the results."""
        results = {'success': 0, 'failed': 0, 'predictions': [], 'errors': []}
        if self.model is None:
            results['errors'].append(self.load_error or 'No model loaded')
            results['failed'] = Regency.query.filter_by(is_active=True).count()
            return results
        history, error = self.prepare_history(year, month)
        if history is None:
            results['errors'].append(error)
            results['failed'] = len(self.model.regions)
            return results
        try:
            out = self.model.predict_next(history)
        except Exception as e:
            results['errors'].append(f'Prediction failed: {e}')
            results['failed'] = len(self.model.regions)
            return results

        for name, o in out.items():
            regency = Regency.query.filter_by(name=name).first()
            try:
                results['predictions'].append(self._save(regency, year, month, o))
                results['success'] += 1
            except Exception as e:
                db.session.rollback()
                results['failed'] += 1
                results['errors'].append(f'{name}: {e}')
        return results

    def _save(self, regency: Regency, year: int, month: int, o: Dict) -> Dict:
        predicted = o['predicted']
        zero_prob = o['zero_probability']
        risk = self._calculate_risk_level(predicted, regency.id, month, year)
        actual = DengueCase.query.filter_by(regency_id=regency.id, year=year, month=month).first()
        fields = dict(
            predicted_cases=predicted, zero_probability=zero_prob,
            confidence_lower=o['min'], confidence_upper=o['max'],   # range over the ensemble seeds
            actual_cases=actual.cases if actual else None,
            risk_level=risk['risk_level'], alert_threshold=risk['alert_threshold'],
            hist_mean=risk['hist_mean'], hist_sd=risk['hist_sd'],
            exceed_probability=risk['exceed_probability'],
            model_version=self.model_version, prediction_date=datetime.utcnow(),
        )
        row = Prediction.query.filter_by(regency_id=regency.id, year=year, month=month).first()
        if row is None:
            row = Prediction(regency_id=regency.id, year=year, month=month, **fields)
            db.session.add(row)
        else:
            for k, v in fields.items():
                setattr(row, k, v)
        db.session.commit()
        return {
            'success': True, 'regency': regency.name, 'year': year, 'month': month,
            'predicted_cases': round(predicted, 1),
            'zero_probability': round(zero_prob * 100, 1),
            'case_probability': round(max(0.0, 1.0 - zero_prob) * 100, 1),
            'confidence_lower': round(o['min'], 1), 'confidence_upper': round(o['max'], 1),
            'risk_level': risk['risk_level'], 'alert_threshold': risk['alert_threshold'],
            'hist_mean': risk['hist_mean'], 'hist_sd': risk['hist_sd'],
        }

    def predict_single_regency(self, regency_id: int, year: int, month: int) -> Dict:
        """Predict one regency. The model predicts all regencies jointly, so all are saved."""
        regency = Regency.query.get(regency_id)
        if not regency:
            return {'success': False, 'message': 'Regency not found'}
        res = self.predict_all_regencies(year, month)
        for p in res['predictions']:
            if p['regency'] == regency.name:
                return p
        return {'success': False, 'message': '; '.join(res['errors']) or f'{regency.name} is not covered by the model'}

    def predict_next_n_months(self, from_year: int, from_month: int, n: int = 3) -> Dict:
        """
        Generate predictions for the next n months starting from the month
        AFTER (from_year, from_month).

        Each month is predicted in order so that the saved prediction for
        month T can serve as the dengue-cases fallback for month T+1 when
        actual case data does not yet exist.

        Args:
            from_year:  Year of the last month with actual data
            from_month: Month of the last month with actual data
            n:          Number of future months to predict (default 3)

        Returns:
            Dictionary with per-month results
        """
        month_results = []
        current_year = from_year
        current_month = from_month

        for _ in range(n):
            # Advance to the next month
            current_month += 1
            if current_month > 12:
                current_month = 1
                current_year += 1

            result = self.predict_all_regencies(current_year, current_month)
            month_results.append({
                'year': current_year,
                'month': current_month,
                'result': result
            })

        total_success = sum(r['result']['success'] for r in month_results)
        total_predictions = sum(
            len(r['result'].get('predictions', [])) for r in month_results
        )

        return {
            'success': True,
            'months_processed': len(month_results),
            'total_predictions': total_predictions,
            'results': month_results,
            'message': (
                f'Generated {total_predictions} predictions '
                f'for {len(month_results)} months'
            )
        }

    def _calculate_risk_level(self, predicted_cases: float, regency_id: int, month: int, year: int) -> dict:
        """
        Calculate alert status based on endemic channel method.
        Threshold = historical mean + 1.25 * SD for the same regency+month,
        using only data from 2021 up to year-1 (exclusive of target year).

        Returns dict with keys: risk_level, alert_threshold, hist_mean, hist_sd
        """
        historical = db.session.query(DengueCase.cases).filter(
            DengueCase.regency_id == regency_id,
            DengueCase.month == month,
            DengueCase.year >= 2021,
            DengueCase.year <= year - 1
        ).all()

        values = [r.cases for r in historical if r.cases is not None]

        if len(values) >= 3:
            hist_mean = float(np.mean(values))
            hist_sd   = float(np.std(values, ddof=1))
        else:
            # Fallback: no enough history — use flat threshold
            hist_mean = float(np.mean(values)) if values else 0.0
            hist_sd   = 0.0

        alert_threshold = hist_mean + 1.25 * hist_sd
        risk_level = 'alert' if predicted_cases > alert_threshold else 'no_alert'

        # P(actual > threshold | actual ~ N(predicted, hist_sd))
        # = 1 - Φ((threshold - predicted) / hist_sd)
        # using math.erfc: 1 - Φ(z) = 0.5 * erfc(z / sqrt(2))
        if hist_sd > 0:
            z = (alert_threshold - predicted_cases) / hist_sd
            exceed_prob = 0.5 * math.erfc(z / math.sqrt(2))
        else:
            exceed_prob = 1.0 if predicted_cases > alert_threshold else 0.0

        return {
            'risk_level': risk_level,
            'alert_threshold': round(alert_threshold, 2),
            'hist_mean': round(hist_mean, 2),
            'hist_sd': round(hist_sd, 2),
            'exceed_probability': round(exceed_prob * 100, 1),
        }
    
    def get_recommendation(self, predicted_cases: float, risk_level: str) -> str:
        """
        Generate health recommendation based on prediction
        
        Args:
            predicted_cases: Number of predicted cases
            risk_level: Risk level
            
        Returns:
            Recommendation text
        """
        recommendations = {
            'no_alert': (
                "Status: NO ALERT. Maintain routine dengue prevention activities:\n"
                "- Continuation of routine vector control and household inspections\n"
                "- Regular health promotion and school-based education\n"
                "- Surveillance system maintenance for early warning detection\n"
                "- Seasonal preparedness activities during pre-wet season transition\n"
                "- Community engagement in long-term environmental management"
            ),
            'alert': (
                "Status: ALERT. Predicted cases exceed endemic threshold — activate response:\n"
                "- Intensify vector control (larval source management, fogging in high-density areas)\n"
                "- Deploy rapid response teams for active case detection and contact tracing\n"
                "- Strengthen community-based surveillance through trained volunteers\n"
                "- Escalate health promotion across all channels (radio, social media, community meetings)\n"
                "- Coordinate healthcare facilities for case management readiness and resource stockpiling"
            ),
        }

        return recommendations.get(risk_level, "No recommendation available")