"""
Unified Data Pipeline Service
Simplifies the complex multi-step data processing into a single integrated service
"""
import pandas as pd
import numpy as np
import requests
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional
import json
import os
from epiweeks import Week
import warnings
warnings.filterwarnings('ignore')

from ..models import db, Regency, DengueCase, ClimateData, NDVIData, DataProcessingLog


class DataPipelineService:
    """
    Unified service to manage all data processing:
    1. Manual dengue case input
    2. Climate data from NASA POWER (monthly point API)
    3. NDVI from Google Earth Engine (MODIS MOD13A3, mean over each regency boundary)
    4. Automatic aggregation to monthly
    """
    
    def __init__(self, config):
        self.config = config
        self.api_delay = config.get('API_DELAY_SECONDS', 1.5)
        self.nasa_power_url = config.get('NASA_POWER_MONTHLY_URL',
                                         'https://power.larc.nasa.gov/api/temporal/monthly/point')
        self.gee_project = config.get('GEE_PROJECT')
        
    # ==========================================
    # 1. DENGUE CASE MANAGEMENT
    # ==========================================
    
    def add_dengue_cases(self, regency_id: int, year: int, month: int, 
                        cases: int, user_id: int, notes: str = None) -> Dict:
        """
        Add or update dengue cases for a specific regency and month
        Replaces the need to download from SKDR
        
        Args:
            regency_id: ID of the regency
            year: Year (e.g., 2024)
            month: Month (1-12)
            cases: Number of dengue cases
            user_id: ID of user entering the data
            notes: Optional notes
            
        Returns:
            Dictionary with status and message
        """
        try:
            # Check if entry exists
            existing = DengueCase.query.filter_by(
                regency_id=regency_id,
                year=year,
                month=month
            ).first()
            
            if existing:
                # Update existing entry
                existing.cases = cases
                existing.notes = notes
                existing.updated_at = datetime.utcnow()
                existing.reported_by_id = user_id
                action = 'updated'
            else:
                # Create new entry
                new_case = DengueCase(
                    regency_id=regency_id,
                    year=year,
                    month=month,
                    cases=cases,
                    data_source='manual',
                    reported_by_id=user_id,
                    notes=notes
                )
                db.session.add(new_case)
                action = 'added'
            
            db.session.commit()
            
            return {
                'success': True,
                'action': action,
                'message': f'Dengue cases {action} successfully'
            }
            
        except Exception as e:
            db.session.rollback()
            return {
                'success': False,
                'message': f'Error: {str(e)}'
            }
    
    def bulk_import_dengue_cases(self, csv_file_path: str, user_id: int) -> Dict:
        """
        Bulk import dengue cases from CSV file
        
        CSV format: Year,Region,Month,Cases
        
        Args:
            csv_file_path: Path to CSV file
            user_id: ID of user importing data
            
        Returns:
            Dictionary with import statistics
        """
        try:
            df = pd.read_csv(csv_file_path)
            
            # Validate required columns
            required_cols = ['Year', 'Region', 'Month', 'Cases']
            if not all(col in df.columns for col in required_cols):
                return {
                    'success': False,
                    'message': f'CSV must contain columns: {", ".join(required_cols)}'
                }
            
            imported = 0
            updated = 0
            errors = []
            
            for idx, row in df.iterrows():
                try:
                    # Find regency by name
                    regency = Regency.query.filter_by(name=row['Region']).first()
                    if not regency:
                        errors.append(f"Row {idx+1}: Regency '{row['Region']}' not found")
                        continue
                    
                    result = self.add_dengue_cases(
                        regency_id=regency.id,
                        year=int(row['Year']),
                        month=int(row['Month']),
                        cases=int(row['Cases']),
                        user_id=user_id
                    )
                    
                    if result['success']:
                        if result['action'] == 'added':
                            imported += 1
                        else:
                            updated += 1
                    else:
                        errors.append(f"Row {idx+1}: {result['message']}")
                        
                except Exception as e:
                    errors.append(f"Row {idx+1}: {str(e)}")
            
            return {
                'success': True,
                'imported': imported,
                'updated': updated,
                'errors': errors,
                'total_rows': len(df)
            }
            
        except Exception as e:
            return {
                'success': False,
                'message': f'Error reading CSV: {str(e)}'
            }
    
    # ==========================================
    # 2. CLIMATE DATA (NASA POWER monthly point API)
    # ==========================================

    # NASA POWER parameter -> ClimateData column. Same variables and units as
    # dinkes_2013_2025/fetch_nasa_power_monthly.py, the data the model is trained on.
    NASA_POWER_PARAMS = {
        'T2M_MIN': 'temperature_min',      # deg C, lowest daily minimum in the month
        'T2M_MAX': 'temperature_max',      # deg C, highest daily maximum in the month
        'T2M': 'temperature_avg',          # deg C, monthly mean
        'RH2M': 'humidity',                # %
        'PRECTOTCORR': 'precipitation_total',  # mm/day, monthly mean of daily totals
        'PS': 'pressure',                  # kPa -> converted to hPa
        'WS10M': 'wind_speed',             # m/s
        'WD10M': 'wind_direction',         # degrees
        'CLOUD_AMT': 'cloud_cover',        # %
    }

    def _fetch_nasa_power(self, lat: float, lon: float, year_start: int, year_end: int,
                          retries: int = 3) -> Dict:
        """One NASA POWER monthly request for a point; returns {(year, month): {column: value}}.

        Months not published yet come back as -999 and are returned as None.
        """
        import time
        params = {
            'parameters': ','.join(self.NASA_POWER_PARAMS),
            'community': 'AG',
            'latitude': round(lat, 4),
            'longitude': round(lon, 4),
            'start': year_start,
            'end': year_end,
            'format': 'JSON',
        }
        last_error = None
        for attempt in range(1, retries + 1):
            try:
                resp = requests.get(self.nasa_power_url, params=params, timeout=120)
                if resp.status_code == 200:
                    break
                last_error = f'HTTP {resp.status_code}: {resp.text[:200]}'
            except requests.RequestException as e:
                last_error = str(e)
            time.sleep(self.api_delay * attempt)
        else:
            raise RuntimeError(f'NASA POWER request failed: {last_error}')

        data = resp.json()
        fill = data.get('header', {}).get('fill_value', -999.0)
        out = {}
        for param, series in data['properties']['parameter'].items():
            col = self.NASA_POWER_PARAMS.get(param)
            if col is None:
                continue
            for yyyymm, value in series.items():
                y, m = int(yyyymm[:4]), int(yyyymm[4:])
                if m == 13:  # annual value
                    continue
                v = None if value is None or value == fill else float(value)
                if v is not None and col == 'pressure':
                    v = round(v * 10, 2)  # kPa -> hPa
                out.setdefault((y, m), {})[col] = v
        return out

    def _save_climate(self, regency_id: int, year: int, month: int, values: Dict) -> bool:
        """Insert or update one ClimateData row; returns False if the month has no data."""
        if not any(v is not None for v in values.values()):
            return False
        row = ClimateData.query.filter_by(regency_id=regency_id, year=year, month=month).first()
        if row is None:
            row = ClimateData(regency_id=regency_id, year=year, month=month)
            db.session.add(row)
        for col, val in values.items():
            setattr(row, col, val)
        row.data_source = 'nasa_power'
        row.fetched_at = datetime.utcnow()
        return True

    def fetch_climate_data_for_month(self, regency_id: int, year: int, month: int) -> Dict:
        """Fetch one month of NASA POWER climate for one regency (at the regency's coordinates)."""
        try:
            regency = Regency.query.get(regency_id)
            if not regency:
                return {'success': False, 'message': 'Regency not found'}
            values = self._fetch_nasa_power(regency.latitude, regency.longitude, year, year).get((year, month), {})
            if not self._save_climate(regency_id, year, month, values):
                return {'success': False,
                        'message': f'NASA POWER has not published {year}-{month:02d} yet'}
            db.session.commit()
            missing = [k for k, v in values.items() if v is None]
            return {'success': True, 'data': values, 'source': 'nasa_power', 'missing': missing}
        except Exception as e:
            db.session.rollback()
            return {'success': False, 'message': f'Error: {str(e)}'}

    def fetch_climate_range(self, year_start: int, year_end: int, user_id: Optional[int] = None,
                            last_month: Optional[Tuple[int, int]] = None) -> Dict:
        """Fetch NASA POWER climate for every month of year_start..year_end, all active regencies.

        One request per regency. Months not published yet are skipped.
        last_month=(year, month) stops at that month.
        """
        import time
        log = DataProcessingLog(user_id=user_id, process_type='climate_fetch', status='started',
                                details={'source': 'nasa_power', 'year_start': year_start, 'year_end': year_end})
        db.session.add(log)
        db.session.commit()
        results = {'success': 0, 'failed': 0, 'skipped_months': 0, 'errors': []}
        try:
            for regency in Regency.query.filter_by(is_active=True).all():
                try:
                    data = self._fetch_nasa_power(regency.latitude, regency.longitude, year_start, year_end)
                except Exception as e:
                    results['failed'] += 1
                    results['errors'].append(f'{regency.name}: {e}')
                    continue
                for (y, m), values in sorted(data.items()):
                    if last_month and (y, m) > tuple(last_month):
                        continue
                    if self._save_climate(regency.id, y, m, values):
                        results['success'] += 1
                    else:
                        results['skipped_months'] += 1
                db.session.commit()
                time.sleep(self.api_delay)
            log.status = 'completed'
            log.records_processed = results['success']
        except Exception as e:
            db.session.rollback()
            log.status = 'failed'
            log.error_message = str(e)
            results['errors'].append(str(e))
        log.completed_at = datetime.utcnow()
        db.session.commit()
        return results

    def fetch_all_climate_data(self, year: int, month: int, user_id: int) -> Dict:
        """
        Fetch NASA POWER climate for all active regencies for one month.
        One-click operation for admin.
        """
        log = DataProcessingLog(user_id=user_id, process_type='climate_fetch', status='started',
                                details={'source': 'nasa_power', 'year': year, 'month': month})
        db.session.add(log)
        db.session.commit()
        results = {'success': 0, 'failed': 0, 'errors': []}
        try:
            import time
            for regency in Regency.query.filter_by(is_active=True).all():
                result = self.fetch_climate_data_for_month(regency.id, year, month)
                if result['success']:
                    results['success'] += 1
                else:
                    results['failed'] += 1
                    results['errors'].append(f"{regency.name}: {result['message']}")
                time.sleep(self.api_delay)
            log.status = 'completed'
            log.records_processed = results['success']
        except Exception as e:
            log.status = 'failed'
            log.error_message = str(e)
            results['errors'].append(str(e))
        log.completed_at = datetime.utcnow()
        db.session.commit()
        return results

    # ==========================================
    # 3. NDVI DATA (Google Earth Engine, MODIS MOD13A3)
    # ==========================================

    GEE_COLLECTION = 'MODIS/061/MOD13A3'   # Terra monthly composite, 1 km
    GEE_BOUNDARIES = 'FAO/GAUL/2015/level2'

    def _ee(self):
        import ee
        if not self.gee_project:
            raise RuntimeError('GEE_PROJECT is not configured (Google Cloud project registered for Earth Engine)')
        ee.Initialize(project=self.gee_project)
        return ee

    def _fetch_ndvi_gee(self, regencies, start: Tuple[int, int], end: Tuple[int, int]) -> Dict:
        """Mean NDVI over each regency's GAUL level-2 boundary for every month start..end.

        Only pixels with SummaryQA 0 (good) or 1 (marginal) are used. Same method as
        dinkes_2013_2025/fetch_gee_ndvi_monthly.py. Returns {(regency_id, year, month): ndvi or None}.
        """
        ee = self._ee()
        gaul = ee.FeatureCollection(self.GEE_BOUNDARIES)
        feats = []
        for r in regencies:
            point = ee.Geometry.Point([float(r.longitude), float(r.latitude)])
            unit = ee.Feature(gaul.filterBounds(point).first())
            feats.append(ee.Feature(unit.geometry(), {'regency_id': r.id}))
        areas = ee.FeatureCollection(feats)

        def qa_masked(img):
            ndvi = img.select('NDVI').multiply(0.0001).updateMask(img.select('SummaryQA').lte(1)).rename('NDVI')
            return ndvi.set('system:time_start', img.get('system:time_start'))

        def per_month(img):
            date = ee.Date(img.get('system:time_start'))
            stats = img.reduceRegions(collection=areas, reducer=ee.Reducer.mean(), scale=1000)
            return stats.map(lambda f: f.set({'year': date.get('year'), 'month': date.get('month')}).setGeometry(None))

        end_excl = (end[0] + 1, 1) if end[1] == 12 else (end[0], end[1] + 1)
        col = (ee.ImageCollection(self.GEE_COLLECTION)
               .filterDate(f'{start[0]}-{start[1]:02d}-01', f'{end_excl[0]}-{end_excl[1]:02d}-01')
               .map(qa_masked))
        rows = col.map(per_month).flatten().getInfo()['features']
        out = {}
        for f in rows:
            p = f['properties']
            v = p.get('mean')
            out[(int(p['regency_id']), int(p['year']), int(p['month']))] = None if v is None else round(float(v), 4)
        return out

    def fetch_ndvi_range(self, start: Tuple[int, int], end: Tuple[int, int],
                         user_id: Optional[int] = None) -> Dict:
        """Fetch monthly NDVI from Earth Engine for all active regencies, start..end inclusive.

        Months with no usable pixel (fully cloudy) are filled by linear interpolation between
        the nearest months with data for that regency (or the nearest month at the ends) and
        stored with is_imputed=True. Months MODIS has not published yet are skipped.
        """
        log = DataProcessingLog(user_id=user_id, process_type='ndvi_fetch', status='started',
                                details={'source': 'gee_mod13a3', 'start': list(start), 'end': list(end)})
        db.session.add(log)
        db.session.commit()
        results = {'success': 0, 'imputed': 0, 'failed': 0, 'errors': []}
        try:
            regencies = Regency.query.filter_by(is_active=True).all()
            values = self._fetch_ndvi_gee(regencies, start, end)
            published = sorted({(y, m) for (_, y, m) in values})
            if not published:
                raise RuntimeError(f'No MOD13A3 images between {start} and {end} (not published yet?)')
            for r in regencies:
                s = pd.Series([values.get((r.id, y, m)) for (y, m) in published], dtype=float)
                if s.notna().sum() == 0:
                    # nothing usable in the range: fall back to the latest stored value
                    filled = s
                else:
                    filled = s.interpolate(limit_direction='both')
                for (y, m), raw, val in zip(published, s, filled):
                    if pd.isna(val):
                        results['failed'] += 1
                        results['errors'].append(f'{r.name} {y}-{m:02d}: no usable NDVI pixels')
                        continue
                    row = NDVIData.query.filter_by(regency_id=r.id, year=y, month=m).first()
                    if row is None:
                        row = NDVIData(regency_id=r.id, year=y, month=m, ndvi_value=float(val))
                        db.session.add(row)
                    row.ndvi_value = round(float(val), 4)
                    row.is_imputed = bool(pd.isna(raw))
                    row.data_source = 'gee_mod13a3'
                    row.processing_date = datetime.utcnow()
                    results['imputed' if pd.isna(raw) else 'success'] += 1
            db.session.commit()
            results['months'] = [f'{y}-{m:02d}' for (y, m) in published]
            log.status = 'completed'
            log.records_processed = results['success'] + results['imputed']
        except Exception as e:
            db.session.rollback()
            log.status = 'failed'
            log.error_message = str(e)
            results['errors'].append(str(e))
        log.completed_at = datetime.utcnow()
        db.session.commit()
        return results

    def fetch_ndvi_month(self, year: int, month: int, user_id: Optional[int] = None) -> Dict:
        """One-click NDVI fetch for one month. A fully cloudy month for a regency is
        filled with that regency's most recent stored value (is_imputed=True)."""
        results = self.fetch_ndvi_range((year, month), (year, month), user_id)
        if results['failed']:
            fill = self.impute_missing_ndvi(year, month)
            if fill.get('success'):
                results['imputed'] += fill.get('imputed', 0)
                results['failed'] -= fill.get('imputed', 0)
        return results
    def impute_missing_ndvi(self, year: int, month: int) -> Dict:
        """
        Fill missing NDVI values using forward/backward fill
        Simplified version of NEO/ndvi_imputation.py
        
        Args:
            year: Year to impute
            month: Month to impute
            
        Returns:
            Dictionary with imputation results
        """
        try:
            regencies = Regency.query.filter_by(is_active=True).all()
            imputed_count = 0
            
            for regency in regencies:
                # Check if NDVI data exists for this month
                existing = NDVIData.query.filter_by(
                    regency_id=regency.id,
                    year=year,
                    month=month
                ).first()
                
                if not existing or existing.ndvi_value is None:
                    # Try forward fill: get most recent NDVI value
                    recent = NDVIData.query.filter(
                        NDVIData.regency_id == regency.id,
                        NDVIData.year * 12 + NDVIData.month < year * 12 + month,
                        NDVIData.ndvi_value.isnot(None)
                    ).order_by(
                        NDVIData.year.desc(),
                        NDVIData.month.desc()
                    ).first()
                    
                    if recent:
                        if existing:
                            existing.ndvi_value = recent.ndvi_value
                            existing.is_imputed = True
                        else:
                            new_ndvi = NDVIData(
                                regency_id=regency.id,
                                year=year,
                                month=month,
                                ndvi_value=recent.ndvi_value,
                                data_source='imputed',
                                is_imputed=True
                            )
                            db.session.add(new_ndvi)
                        
                        imputed_count += 1
            
            db.session.commit()
            
            return {
                'success': True,
                'imputed': imputed_count,
                'message': f'Imputed {imputed_count} missing NDVI values'
            }
            
        except Exception as e:
            db.session.rollback()
            return {
                'success': False,
                'message': f'Error during imputation: {str(e)}'
            }
    
    # ==========================================
    # 4. DATA EXPORT
    # ==========================================
    
    def export_to_csv(self, year_start: int, year_end: int, output_path: str) -> Dict:
        """
        Export all data to CSV format matching the original structure
        Format: Year,Region,Month,Cases,Latitude,Longitude,NDVI,Climate_Variables...
        
        Args:
            year_start: Start year
            year_end: End year
            output_path: Path to save CSV file
            
        Returns:
            Dictionary with export results
        """
        try:
            records = []
            
            regencies = Regency.query.filter_by(is_active=True).all()
            
            for year in range(year_start, year_end + 1):
                for month in range(1, 13):
                    for regency in regencies:
                        # Get dengue cases
                        dengue = DengueCase.query.filter_by(
                            regency_id=regency.id,
                            year=year,
                            month=month
                        ).first()
                        
                        # Get climate data
                        climate = ClimateData.query.filter_by(
                            regency_id=regency.id,
                            year=year,
                            month=month
                        ).first()
                        
                        # Get NDVI data
                        ndvi = NDVIData.query.filter_by(
                            regency_id=regency.id,
                            year=year,
                            month=month
                        ).first()
                        
                        # Create record
                        record = {
                            'Year': year,
                            'Region': regency.name,
                            'Month': month,
                            'Cases': dengue.cases if dengue else 0,
                            'Latitude': regency.latitude,
                            'Longitude': regency.longitude,
                            'NDVI': ndvi.ndvi_value if ndvi else None,
                            'Cloud_Cover': climate.cloud_cover if climate else None,
                            'Humidity': climate.humidity if climate else None,
                            'Precipitation_Total': climate.precipitation_total if climate else None,
                            'Temperature_Min': climate.temperature_min if climate else None,
                            'Temperature_Max': climate.temperature_max if climate else None,
                            'Temperature_Avg': climate.temperature_avg if climate else None,
                            'Pressure': climate.pressure if climate else None,
                            'Wind_Speed': climate.wind_speed if climate else None,
                            'Wind_Direction': climate.wind_direction if climate else None
                        }
                        
                        records.append(record)
            
            # Create DataFrame and save
            df = pd.DataFrame(records)
            df.to_csv(output_path, index=False)
            
            return {
                'success': True,
                'records': len(records),
                'file_path': output_path,
                'message': f'Exported {len(records)} records to {output_path}'
            }
            
        except Exception as e:
            return {
                'success': False,
                'message': f'Error exporting data: {str(e)}'
            }
