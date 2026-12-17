"""
Model Training Service
Trains the STGNN ensemble with app/services/stgnn_engine.py (same model code and
target-month split as the DINKES experiments) and registers it as a ModelVersion.
"""
import os
import pandas as pd
import numpy as np
from datetime import datetime
from typing import Dict, Optional

from . import stgnn_engine
from ..models import db, Regency, DengueCase, ClimateData, NDVIData, ModelVersion, DataProcessingLog

TRAINING_AVAILABLE = stgnn_engine.engine_available()


class TrainingService:
    """Service for training STGNN models"""
    
    def __init__(self, config):
        self.config = config
    
    def export_training_data(self, year_start: int, year_end: int, 
                            output_path: str) -> Dict:
        """
        Export data from database to CSV format for training
        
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
                        
                        # Only include if we have all data
                        if dengue and climate and ndvi:
                            record = {
                                'Year': year,
                                'Region': regency.name,
                                'Month': month,
                                'Cases': dengue.cases,
                                'Latitude': regency.latitude,
                                'Longitude': regency.longitude,
                                'NDVI': ndvi.ndvi_value,
                                'Cloud_Cover': climate.cloud_cover,
                                'Humidity': climate.humidity,
                                'Precipitation_Total': climate.precipitation_total,
                                'Temperature_Min': climate.temperature_min,
                                'Temperature_Max': climate.temperature_max,
                                'Temperature_Avg': climate.temperature_avg,
                                'Pressure': climate.pressure,
                                'Wind_Speed': climate.wind_speed,
                                'Wind_Direction': climate.wind_direction
                            }
                            records.append(record)
            
            if len(records) == 0:
                return {
                    'success': False,
                    'message': 'No complete data found for the specified period'
                }
            
            # The model needs the same months for every regency: keep only months
            # that are complete for all active regencies.
            df = pd.DataFrame(records)
            complete = df.groupby(['Year', 'Month'])['Region'].transform('size') == len(regencies)
            dropped = sorted({f"{y}-{m:02d}" for y, m in df.loc[~complete, ['Year', 'Month']].itertuples(index=False)})
            df = df[complete].reset_index(drop=True)
            if df.empty:
                return {'success': False,
                        'message': 'No month has complete data for all regencies in the specified period'}
            df.to_csv(output_path, index=False)
            
            return {
                'success': True,
                'records': len(df),
                'file_path': output_path,
                'skipped_months': dropped,
                'message': f'Exported {len(df)} records to {output_path}'
                           + (f' (skipped incomplete months: {", ".join(dropped)})' if dropped else '')
            }
            
        except Exception as e:
            return {
                'success': False,
                'message': f'Error exporting data: {str(e)}'
            }
    
    def train_model(self, data_csv_path: str, model_name: str,
                   user_id: int, description: str = '') -> Dict:
        """
        Train a new STGNN ensemble on a training CSV (Year, Region, Month, Cases,
        Latitude, Longitude, NDVI, climate columns; all regencies, same months).

        The last TRAIN_VAL_MONTHS target months are used for early stopping and the
        reported metrics; the persistence forecast ("next month = this month") is
        scored on the same months for comparison. The model is not activated.
        """
        if not TRAINING_AVAILABLE:
            return {'success': False, 'message': 'Training modules not available. Please check installation.'}

        seeds = list(range(int(self.config.get('TRAIN_SEEDS', 5))))
        val_months = int(self.config.get('TRAIN_VAL_MONTHS', 6))
        use_ndvi = bool(self.config.get('TRAIN_USE_NDVI', True))
        log = DataProcessingLog(user_id=user_id, process_type='model_training', status='started',
                                details={'model_name': model_name, 'data_file': data_csv_path,
                                         'seeds': len(seeds), 'use_ndvi': use_ndvi})
        db.session.add(log)
        db.session.commit()

        try:
            df = pd.read_csv(data_csv_path)
            print(f"Training {model_name} on {data_csv_path}: {len(df)} rows, {len(seeds)} seeds")
            ckpt = stgnn_engine.train_ensemble(df, seeds, use_ndvi=use_ndvi, val_months=val_months)
            meta = ckpt['metadata']

            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            model_dir = self.config.get('MODEL_FOLDER', 'models')
            os.makedirs(model_dir, exist_ok=True)
            model_path = os.path.join(model_dir, f"{model_name.replace(' ', '_')}_{timestamp}.pth")
            import torch
            torch.save(ckpt, model_path)

            vm, pm = meta['val_metrics'], meta['baseline_metrics']['persistence']
            summary = (f"STGNN ensemble of {len(seeds)} seeds, {'with' if use_ndvi else 'without'} NDVI. "
                       f"Data {meta['data_period']}; validation {meta['val_period']}: "
                       f"MAE {vm['mae']:.1f} (persistence {pm['mae']:.1f}).")
            version = ModelVersion(
                version_name=model_name,
                model_file=model_path,
                description=(description + '\n' + summary).strip(),
                mae=vm['mae'], rmse=vm['rmse'], r2_score=vm['r2'],
                training_data_file=data_csv_path,
                training_date=datetime.utcnow(),
                training_samples=meta['n_train_samples'],
                is_active=False,
            )
            db.session.add(version)
            log.status = 'completed'
            log.records_processed = meta['n_train_samples']
            log.completed_at = datetime.utcnow()
            log.details = {'model_name': model_name, 'data_file': data_csv_path,
                           'metrics': vm, 'persistence': pm, 'val_period': meta['val_period'],
                           'best_epochs': meta['best_epochs']}
            db.session.commit()

            return {
                'success': True,
                'model_id': version.id,
                'model_path': model_path,
                'metrics': {**vm, 'loss': 0.0},
                'baseline_persistence': pm,
                'val_period': meta['val_period'],
                'training_samples': meta['n_train_samples'],
                'message': f'Model "{model_name}" trained successfully. {summary}',
            }

        except Exception as e:
            db.session.rollback()
            log.status = 'failed'
            log.error_message = str(e)
            log.completed_at = datetime.utcnow()
            db.session.commit()
            import traceback
            error_detail = traceback.format_exc()
            print(f"Training error: {error_detail}")
            return {'success': False, 'message': f'Training failed: {str(e)}', 'error_detail': error_detail}

    def get_training_status(self) -> Dict:
        """
        Get current training status and available models
        
        Returns:
            Dictionary with training status information
        """
        try:
            # Get all model versions
            models = ModelVersion.query.order_by(
                ModelVersion.training_date.desc()
            ).all()
            
            # Get active model
            active_model = ModelVersion.query.filter_by(is_active=True).first()
            
            # Get recent training logs
            recent_logs = DataProcessingLog.query.filter_by(
                process_type='model_training'
            ).order_by(DataProcessingLog.started_at.desc()).limit(5).all()
            
            return {
                'success': True,
                'total_models': len(models),
                'active_model': {
                    'id': active_model.id,
                    'name': active_model.version_name,
                    'mae': active_model.mae,
                    'rmse': active_model.rmse,
                    'r2_score': active_model.r2_score
                } if active_model else None,
                'recent_models': [
                    {
                        'id': m.id,
                        'name': m.version_name,
                        'date': m.training_date.strftime('%Y-%m-%d %H:%M') if m.training_date else 'N/A',
                        'mae': m.mae,
                        'is_active': m.is_active
                    } for m in models[:5]
                ],
                'recent_training_logs': [
                    {
                        'status': log.status,
                        'started': log.started_at.strftime('%Y-%m-%d %H:%M') if log.started_at else 'N/A',
                        'details': log.details
                    } for log in recent_logs
                ],
                'training_available': TRAINING_AVAILABLE
            }
            
        except Exception as e:
            return {
                'success': False,
                'message': f'Error getting training status: {str(e)}'
            }
    
    def activate_model(self, model_id: int) -> Dict:
        """
        Activate a specific model version
        
        Args:
            model_id: ID of model to activate
            
        Returns:
            Dictionary with activation result
        """
        try:
            model = ModelVersion.query.get(model_id)
            if not model:
                return {
                    'success': False,
                    'message': 'Model not found'
                }
            if not stgnn_engine.is_engine_checkpoint(model.model_file):
                return {
                    'success': False,
                    'message': (f'Model "{model.version_name}" cannot be used for predictions: the file stores '
                                'weights only (trained before the current format) or is missing. Train a new model.')
                }

            # Deactivate all models, then activate the selected one
            ModelVersion.query.update({'is_active': False})
            
            model.is_active = True
            db.session.commit()
            
            return {
                'success': True,
                'message': f'Model "{model.version_name}" activated successfully'
            }
            
        except Exception as e:
            db.session.rollback()
            return {
                'success': False,
                'message': f'Error activating model: {str(e)}'
            }
