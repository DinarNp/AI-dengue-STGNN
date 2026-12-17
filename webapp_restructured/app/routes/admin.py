"""
Admin Routes
Routes for admin users to manage data and system
"""
from flask import Blueprint, render_template, request, jsonify, flash, redirect, url_for, send_file, current_app
from flask_login import current_user
import os
from datetime import datetime
from werkzeug.utils import secure_filename

from ..services.trend import attach_predictions
from ..models import db, Regency, DengueCase, ClimateData, NDVIData, ModelVersion, DataProcessingLog, Prediction, User
from ..services.auth import admin_required
from ..i18n import get_lang, make_t
from ..services.data_pipeline import DataPipelineService
from ..services.prediction import PredictionService
from ..services.training import TrainingService

admin = Blueprint('admin', __name__, url_prefix='/admin')


@admin.route('/dashboard')
@admin_required
def dashboard():
    """Admin dashboard"""
    import numpy as _np

    # Get statistics
    stats = {
        'total_regencies': Regency.query.filter_by(is_active=True).count(),
        'total_cases': db.session.query(db.func.sum(DengueCase.cases)).scalar() or 0,
        'total_users': db.session.query(db.func.count(db.distinct('users.id'))).scalar() or 0,
        'latest_data_month': db.session.query(
            db.func.max(DengueCase.year * 12 + DengueCase.month)
        ).scalar()
    }

    # Get recent processing logs
    recent_logs = DataProcessingLog.query.order_by(
        DataProcessingLog.started_at.desc()
    ).limit(10).all()

    # Get active model
    active_model = ModelVersion.query.filter_by(is_active=True).first()

    # Build chart data per regency (last 24 actual + 3 forecast + threshold)
    regencies_list = Regency.query.filter_by(is_active=True).order_by(Regency.id).all()
    all_chart_data = []
    for reg in regencies_list:
        recent_cases = DengueCase.query.filter_by(regency_id=reg.id)\
            .order_by(DengueCase.year.desc(), DengueCase.month.desc()).limit(current_app.config.get('TREND_ACTUAL_MONTHS', 12)).all()
        monthly_trend = [{'month': f"{c.year}-{c.month:02d}", 'cases': c.cases}
                         for c in reversed(recent_cases)]

        if recent_cases:
            ly, lm = recent_cases[0].year, recent_cases[0].month
        else:
            now = datetime.now()
            ly, lm = now.year, now.month

        prediction_trend = []
        py, pm = ly, lm
        for _ in range(current_app.config.get('FORECAST_MONTHS', 12)):
            pm += 1
            if pm > 12:
                pm = 1
                py += 1
            pred = Prediction.query.filter_by(regency_id=reg.id, year=py, month=pm).first()
            prediction_trend.append({
                'month': f"{py}-{pm:02d}",
                'cases': round(float(pred.predicted_cases), 1) if pred else None
            })

        threshold_trend = []
        for item in monthly_trend:
            parts = item['month'].split('-')
            yoi, moi = int(parts[0]), int(parts[1])
            hist_vals = db.session.query(DengueCase.cases).filter(
                DengueCase.regency_id == reg.id,
                DengueCase.month == moi,
                DengueCase.year >= 2021,
                DengueCase.year <= yoi - 1
            ).all()
            vals = [r.cases for r in hist_vals if r.cases is not None]
            if len(vals) >= 2:
                hm = float(_np.mean(vals))
                hs = float(_np.std(vals, ddof=1))
                threshold_trend.append(round(hm + 1.25 * hs, 1))
            elif vals:
                threshold_trend.append(round(float(vals[0]), 1))
            else:
                threshold_trend.append(None)
        for item in prediction_trend:
            parts = item['month'].split('-')
            py2, pm2 = int(parts[0]), int(parts[1])
            pred2 = Prediction.query.filter_by(regency_id=reg.id, year=py2, month=pm2).first()
            if pred2 and pred2.alert_threshold is not None:
                threshold_trend.append(round(float(pred2.alert_threshold), 1))
            else:
                threshold_trend.append(None)

        all_chart_data.append({
            'regency_id': reg.id,
            'regency_name': reg.name,
            'monthly_trend': attach_predictions(reg.id, monthly_trend),
            'prediction_trend': prediction_trend,
            'threshold_trend': threshold_trend,
        })

    return render_template('admin/dashboard.html',
                         stats=stats,
                         recent_logs=recent_logs,
                         active_model=active_model,
                         all_chart_data=all_chart_data)


@admin.route('/data-management')
@admin_required
def data_management():
    """Data management interface"""
    regencies = Regency.query.filter_by(is_active=True).all()
    
    # Get data completeness statistics
    data_stats = []
    for regency in regencies:
        latest_dengue = DengueCase.query.filter_by(
            regency_id=regency.id
        ).order_by(DengueCase.year.desc(), DengueCase.month.desc()).first()

        latest_climate = ClimateData.query.filter_by(
            regency_id=regency.id
        ).order_by(ClimateData.year.desc(), ClimateData.month.desc()).first()

        latest_ndvi = NDVIData.query.filter_by(
            regency_id=regency.id
        ).order_by(NDVIData.year.desc(), NDVIData.month.desc()).first()

        # --- Overall completeness: months with ALL 3 types present ---
        # Collect distinct (year, month) sets per data type for this regency
        dengue_months = set(
            (r.year, r.month) for r in
            DengueCase.query.filter_by(regency_id=regency.id)
            .with_entities(DengueCase.year, DengueCase.month).all()
        )
        climate_months = set(
            (r.year, r.month) for r in
            ClimateData.query.filter_by(regency_id=regency.id)
            .with_entities(ClimateData.year, ClimateData.month).all()
        )
        ndvi_months = set(
            (r.year, r.month) for r in
            NDVIData.query.filter_by(regency_id=regency.id)
            .with_entities(NDVIData.year, NDVIData.month).all()
        )

        all_months = dengue_months | climate_months | ndvi_months
        complete_months = dengue_months & climate_months & ndvi_months

        completeness_pct = (
            round(len(complete_months) / len(all_months) * 100)
            if all_months else 0
        )

        data_stats.append({
            'regency_id': regency.id,
            'regency': regency.name,
            'latest_dengue': f"{latest_dengue.year}-{latest_dengue.month:02d}" if latest_dengue else 'N/A',
            'latest_climate': f"{latest_climate.year}-{latest_climate.month:02d}" if latest_climate else 'N/A',
            'latest_ndvi': f"{latest_ndvi.year}-{latest_ndvi.month:02d}" if latest_ndvi else 'N/A',
            'completeness_pct': completeness_pct,
        })
    
    return render_template('admin/data_management.html',
                         regencies=regencies,
                         data_stats=data_stats,
                         now=datetime.now())


@admin.route('/data/dengue/add', methods=['POST'])
@admin_required
def add_dengue_data():
    """Add or update dengue case data"""
    try:
        data = request.get_json()
        regency_id = int(data['regency_id'])
        year       = int(data['year'])
        month      = int(data['month'])
        cases      = int(data['cases'])
        notes      = data.get('notes', '')

        existing = DengueCase.query.filter_by(
            regency_id=regency_id, year=year, month=month
        ).first()

        if existing:
            existing.cases = cases
            existing.notes = notes
            existing.updated_at = datetime.utcnow()
            existing.reported_by_id = current_user.id
            action = 'updated'
        else:
            db.session.add(DengueCase(
                regency_id=regency_id,
                year=year,
                month=month,
                cases=cases,
                notes=notes,
                data_source='manual',
                reported_by_id=current_user.id
            ))
            action = 'added'

        db.session.commit()
        return jsonify({'success': True, 'action': action,
                        'message': f'Dengue cases {action} successfully'})

    except Exception as e:
        db.session.rollback()
        return jsonify({'success': False, 'message': str(e)}), 400


@admin.route('/data/dengue/<int:case_id>/edit', methods=['PATCH'])
@admin_required
def edit_dengue_case(case_id):
    """Edit dengue case value"""
    try:
        data = request.get_json()
        case = DengueCase.query.get_or_404(case_id)
        case.cases = int(data['cases'])
        case.updated_at = datetime.utcnow()
        db.session.commit()
        return jsonify({'success': True, 'message': 'Case updated successfully', 'cases': case.cases})
    except Exception as e:
        db.session.rollback()
        return jsonify({'success': False, 'message': str(e)}), 400


@admin.route('/data/dengue/bulk-import', methods=['POST'])
@admin_required
def bulk_import_dengue():
    """Bulk import dengue cases from CSV"""
    try:
        if 'file' not in request.files:
            return jsonify({'success': False, 'message': 'No file uploaded'}), 400
        
        file = request.files['file']
        
        if file.filename == '':
            return jsonify({'success': False, 'message': 'No file selected'}), 400
        
        # Save uploaded file
        filename = secure_filename(file.filename)
        upload_path = os.path.join(current_app.config['UPLOAD_FOLDER'], filename)
        file.save(upload_path)
        
        # Import data
        pipeline = DataPipelineService(current_app.config)
        result = pipeline.bulk_import_dengue_cases(upload_path, current_user.id)
        
        # Clean up uploaded file
        os.remove(upload_path)
        
        return jsonify(result)
        
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)}), 400


@admin.route('/data/climate/fetch', methods=['POST'])
@admin_required
def fetch_climate_data():
    """
    Fetch climate data for all regencies for a specific month
    ONE-CLICK OPERATION replacing the manual API calls
    """
    try:
        data = request.get_json()
        year = int(data['year'])
        month = int(data['month'])
        
        pipeline = DataPipelineService(current_app.config)
        result = pipeline.fetch_all_climate_data(year, month, current_user.id)
        
        return jsonify(result)
        
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)}), 400


@admin.route('/data/ndvi/fetch', methods=['POST'])
@admin_required
def fetch_ndvi_data():
    """
    Fetch monthly NDVI for all regencies from Google Earth Engine (MODIS MOD13A3):
    mean over each regency boundary, cloudy pixels removed. A fully cloudy month is
    filled with the regency's latest value and flagged as imputed.
    """
    try:
        data = request.get_json()
        year = int(data['year'])
        month = int(data['month'])
        pipeline = DataPipelineService(current_app.config)
        result = pipeline.fetch_ndvi_month(year, month, current_user.id)
        return jsonify(result)
    except Exception as e:
        return jsonify({'success': 0, 'failed': 0, 'errors': [str(e)]}), 400


@admin.route('/data/export', methods=['POST'])
@admin_required
def export_data():
    """
    Export data to CSV format
    CREATES the data_monthly_5kab_YYYY_YYYY_ndvi.csv file
    """
    try:
        data = request.get_json()
        year_start = int(data['year_start'])
        year_end = int(data['year_end'])
        
        # Create filename
        filename = f"data_monthly_5kab_{year_start}_{year_end}_ndvi.csv"
        output_path = os.path.join(current_app.config['PROCESSED_DATA_FOLDER'], filename)
        
        # Export data
        pipeline = DataPipelineService(current_app.config)
        result = pipeline.export_to_csv(year_start, year_end, output_path)
        
        if result['success']:
            return send_file(
                output_path,
                mimetype='text/csv',
                as_attachment=True,
                download_name=filename
            )
        else:
            return jsonify(result), 400
        
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)}), 400


@admin.route('/predictions/generate', methods=['POST'])
@admin_required
def generate_predictions():
    """Generate predictions for all regencies"""
    try:
        data = request.get_json()
        year = int(data['year'])
        month = int(data['month'])
        
        prediction_service = PredictionService(current_app.config)
        result = prediction_service.predict_all_regencies(year, month)
        
        return jsonify(result)
        
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)}), 400


@admin.route('/model/upload', methods=['POST'])
@admin_required
def upload_model():
    """Upload new model file"""
    try:
        if 'file' not in request.files:
            return jsonify({'success': False, 'message': 'No file uploaded'}), 400
        
        file = request.files['file']
        version_name = request.form['version_name']
        description = request.form.get('description', '')
        
        if file.filename == '':
            return jsonify({'success': False, 'message': 'No file selected'}), 400
        
        # Save model file
        filename = secure_filename(file.filename)
        model_path = os.path.join(current_app.config['MODEL_FOLDER'], filename)
        file.save(model_path)
        
        # Create model version record
        new_model = ModelVersion(
            version_name=version_name,
            model_file=model_path,
            description=description,
            training_date=datetime.utcnow()
        )
        db.session.add(new_model)
        db.session.commit()
        
        return jsonify({
            'success': True,
            'message': f'Model {version_name} uploaded successfully'
        })
        
    except Exception as e:
        db.session.rollback()
        return jsonify({'success': False, 'message': str(e)}), 400


@admin.route('/model/activate/<int:model_id>', methods=['POST'])
@admin_required
def activate_model(model_id):
    """Activate a model version (refuses files that are not full STGNN checkpoints)"""
    try:
        result = TrainingService(current_app.config).activate_model(model_id)
        return jsonify(result), (200 if result['success'] else 400)
    except Exception as e:
        db.session.rollback()
        return jsonify({'success': False, 'message': str(e)}), 400


@admin.route('/logs')
@admin_required
def view_logs():
    """View data processing logs"""
    logs = DataProcessingLog.query.order_by(
        DataProcessingLog.started_at.desc()
    ).limit(100).all()
    
    return render_template('admin/logs.html', logs=logs)


# Import current_app
from flask import current_app


@admin.route('/training')
@admin_required
def training():
    """Model training interface"""
    training_service = TrainingService(current_app.config)
    status = training_service.get_training_status()
    
    # Get all models for selection
    all_models = ModelVersion.query.order_by(
        ModelVersion.training_date.desc()
    ).all()
    
    return render_template('admin/training.html',
                         status=status,
                         all_models=all_models)


@admin.route('/training/export-data', methods=['POST'])
@admin_required
def export_training_data():
    """Export data for model training"""
    try:
        data = request.get_json()
        year_start = int(data['year_start'])
        year_end = int(data['year_end'])
        
        # Create filename
        filename = f"training_data_{year_start}_{year_end}.csv"
        output_path = os.path.join(current_app.config['PROCESSED_DATA_FOLDER'], filename)
        
        # Export data
        training_service = TrainingService(current_app.config)
        result = training_service.export_training_data(year_start, year_end, output_path)
        
        if result['success']:
            return jsonify({
                'success': True,
                'filename': filename,
                'records': result['records'],
                'message': result['message']
            })
        else:
            return jsonify(result), 400
        
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)}), 400


@admin.route('/training/train-model', methods=['POST'])
@admin_required
def train_model():
    """Train a new model"""
    try:
        data = request.get_json()
        
        # Get training data file
        data_filename = data.get('data_filename')
        if not data_filename:
            return jsonify({
                'success': False,
                'message': 'Data filename is required'
            }), 400
        
        data_path = os.path.join(current_app.config['PROCESSED_DATA_FOLDER'], data_filename)
        
        if not os.path.exists(data_path):
            return jsonify({
                'success': False,
                'message': f'Data file not found: {data_filename}'
            }), 400
        
        model_name = data.get('model_name', f'Model_{datetime.now().strftime("%Y%m%d_%H%M%S")}')
        description = data.get('description', '')
        
        # Start training
        training_service = TrainingService(current_app.config)
        result = training_service.train_model(
            data_csv_path=data_path,
            model_name=model_name,
            user_id=current_user.id,
            description=description
        )
        
        return jsonify(result)
        
    except Exception as e:
        import traceback
        return jsonify({
            'success': False,
            'message': str(e),
            'traceback': traceback.format_exc()
        }), 400


@admin.route('/training/activate-model/<int:model_id>', methods=['POST'])
@admin_required
def activate_training_model(model_id):
    """Activate a trained model"""
    try:
        training_service = TrainingService(current_app.config)
        result = training_service.activate_model(model_id)
        
        if result['success']:
            # Reload prediction service with new model
            prediction_service = PredictionService(current_app.config)
            prediction_service.load_active_model()
        
        return jsonify(result)
        
    except Exception as e:
        return jsonify({
            'success': False,
            'message': str(e)
        }), 400


@admin.route('/training/delete-model/<int:model_id>', methods=['DELETE'])
@admin_required
def delete_model(model_id):
    """Delete a model version"""
    try:
        model = ModelVersion.query.get(model_id)
        
        if not model:
            return jsonify({
                'success': False,
                'message': 'Model not found'
            }), 404
        
        if model.is_active:
            return jsonify({
                'success': False,
                'message': 'Cannot delete active model. Please activate another model first.'
            }), 400
        
        # Delete model file
        if os.path.exists(model.model_file):
            os.remove(model.model_file)
        
        # Delete database record
        db.session.delete(model)
        db.session.commit()
        
        return jsonify({
            'success': True,
            'message': f'Model "{model.version_name}" deleted successfully'
        })
        
    except Exception as e:
        db.session.rollback()
        return jsonify({
            'success': False,
            'message': str(e)
        }), 400


# ==========================================
# DATA MANAGEMENT ROUTES
# ==========================================

@admin.route('/data/view/<data_type>')
@admin_required
def view_data(data_type):
    """View data table with pagination"""
    page = request.args.get('page', 1, type=int)
    regency_id = request.args.get('regency_id', type=int)
    per_page = 50

    regency = Regency.query.get(regency_id) if regency_id else None

    if data_type == 'dengue':
        q = DengueCase.query
        if regency_id:
            q = q.filter_by(regency_id=regency_id)
        records = q.order_by(
            DengueCase.year.desc(), DengueCase.month.desc()
        ).paginate(page=page, per_page=per_page, error_out=False)
    elif data_type == 'climate':
        q = ClimateData.query
        if regency_id:
            q = q.filter_by(regency_id=regency_id)
        records = q.order_by(
            ClimateData.year.desc(), ClimateData.month.desc()
        ).paginate(page=page, per_page=per_page, error_out=False)
    elif data_type == 'ndvi':
        q = NDVIData.query
        if regency_id:
            q = q.filter_by(regency_id=regency_id)
        records = q.order_by(
            NDVIData.year.desc(), NDVIData.month.desc()
        ).paginate(page=page, per_page=per_page, error_out=False)
    else:
        flash('Invalid data type', 'danger')
        return redirect(url_for('admin.data_management'))

    return render_template('admin/data_view.html',
                         data_type=data_type,
                         records=records,
                         regency=regency,
                         regency_id=regency_id)


@admin.route('/data/template/<data_type>')
@admin_required
def download_template(data_type):
    """Return a CSV template for the given data type with correct headers and regency names"""
    import io
    import csv
    from flask import Response

    regencies = [r.name for r in Regency.query.filter_by(is_active=True).order_by(Regency.id).all()]

    output = io.StringIO()

    if data_type == 'dengue':
        fieldnames = ['Year', 'Month', 'Region', 'Cases', 'Notes']
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        for name in regencies:
            writer.writerow({'Year': 2024, 'Month': 1, 'Region': name, 'Cases': 0, 'Notes': ''})

    elif data_type == 'climate':
        fieldnames = ['Year', 'Month', 'Region', 'Temperature_Min', 'Temperature_Max',
                      'Temperature_Avg', 'Humidity', 'Precipitation_Total',
                      'Pressure', 'Wind_Speed', 'Wind_Direction', 'Cloud_Cover']
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        for name in regencies:
            writer.writerow({'Year': 2024, 'Month': 1, 'Region': name,
                             'Temperature_Min': '', 'Temperature_Max': '', 'Temperature_Avg': '',
                             'Humidity': '', 'Precipitation_Total': '', 'Pressure': '',
                             'Wind_Speed': '', 'Wind_Direction': '', 'Cloud_Cover': ''})

    elif data_type == 'ndvi':
        fieldnames = ['Year', 'Month', 'Region', 'NDVI', 'Is_Imputed']
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        for name in regencies:
            writer.writerow({'Year': 2024, 'Month': 1, 'Region': name, 'NDVI': '', 'Is_Imputed': 'No'})

    else:
        return jsonify({'success': False, 'message': 'Invalid data type'}), 400

    output.seek(0)
    return Response(
        output.getvalue(),
        mimetype='text/csv',
        headers={'Content-Disposition': f'attachment; filename={data_type}_template.csv'}
    )


@admin.route('/data/export-csv/<data_type>')
@admin_required
def export_csv(data_type):
    """Export data to CSV file"""
    from ..services.csv_manager import CSVDataManager
    
    csv_manager = CSVDataManager(current_app.config)
    
    if data_type == 'dengue':
        result = csv_manager.export_dengue_cases()
    elif data_type == 'climate':
        result = csv_manager.export_climate_data()
    elif data_type == 'ndvi':
        result = csv_manager.export_ndvi_data()
    else:
        return jsonify({'success': False, 'message': 'Invalid data type'}), 400
    
    if result['success']:
        return send_file(result['filepath'], as_attachment=True)
    else:
        return jsonify(result), 400


@admin.route('/data/import-csv/<data_type>', methods=['POST'])
@admin_required
def import_csv(data_type):
    """Import data from CSV file"""
    from ..services.csv_manager import CSVDataManager
    
    try:
        if 'file' not in request.files:
            return jsonify({'success': False, 'message': 'No file uploaded'}), 400
        
        file = request.files['file']
        if file.filename == '':
            return jsonify({'success': False, 'message': 'No file selected'}), 400
        
        # Save uploaded file
        from werkzeug.utils import secure_filename
        filename = secure_filename(file.filename)
        upload_path = os.path.join(current_app.config['UPLOAD_FOLDER'], filename)
        file.save(upload_path)
        
        # Import data
        csv_manager = CSVDataManager(current_app.config)
        
        if data_type == 'dengue':
            result = csv_manager.import_dengue_cases(upload_path, current_user.id)
        elif data_type == 'climate':
            result = csv_manager.import_climate_data(upload_path)
        elif data_type == 'ndvi':
            result = csv_manager.import_ndvi_data(upload_path)
        else:
            return jsonify({'success': False, 'message': 'Invalid data type'}), 400
        
        # Clean up uploaded file
        os.remove(upload_path)
        
        return jsonify(result)
        
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)}), 400


@admin.route('/data/validate', methods=['POST'])
@admin_required
def validate_data():
    """Validate data completeness for training"""
    from ..services.csv_manager import CSVDataManager
    
    try:
        data = request.get_json()
        year_start = int(data.get('year_start', 2021))
        year_end = int(data.get('year_end', 2024))
        
        csv_manager = CSVDataManager(current_app.config)
        result = csv_manager.validate_data_completeness(year_start, year_end)
        
        return jsonify(result)
        
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)}), 400


@admin.route('/data/merge-for-training', methods=['POST'])
@admin_required
def merge_for_training():
    """Merge data for training"""
    from ..services.csv_manager import CSVDataManager
    
    try:
        data = request.get_json()
        year_start = int(data.get('year_start', 2021))
        year_end = int(data.get('year_end', 2024))
        
        csv_manager = CSVDataManager(current_app.config)
        result = csv_manager.merge_data_for_training(year_start, year_end)
        
        return jsonify(result)
        
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)}), 400


# ==========================================
# PREDICTION MANAGEMENT ROUTES
# ==========================================

@admin.route('/predictions-manage')
@admin_required
def predictions_manage():
    """Prediction management interface"""
    from ..models import Prediction
    
    # Get recent predictions
    recent_predictions = db.session.query(
        Prediction.year,
        Prediction.month,
        db.func.count(Prediction.id).label('count'),
        db.func.avg(Prediction.predicted_cases).label('avg_predicted')
    ).group_by(
        Prediction.year,
        Prediction.month
    ).order_by(
        Prediction.year.desc(),
        Prediction.month.desc()
    ).limit(12).all()
    
    # Get active model
    active_model = ModelVersion.query.filter_by(is_active=True).first()
    
    # Last month with actual cases for every regency (default start for "next months")
    n_regencies = Regency.query.filter_by(is_active=True).count()
    complete = db.session.query(DengueCase.year, DengueCase.month).group_by(
        DengueCase.year, DengueCase.month).having(db.func.count(DengueCase.id) >= n_regencies).order_by(
        DengueCase.year.desc(), DengueCase.month.desc()).first()
    latest_year, latest_month = (complete.year, complete.month) if complete else (datetime.now().year, 1)

    return render_template('admin/predictions_manage.html',
                         recent_predictions=recent_predictions,
                         active_model=active_model,
                         latest_year=latest_year, latest_month=latest_month,
                         forecast_months_n=current_app.config.get('FORECAST_MONTHS', 12))


@admin.route('/predictions/generate-next-months', methods=['POST'])
@admin_required
def generate_next_months():
    """Generate predictions for the next N months from the latest data month"""
    try:
        data = request.get_json()
        from_year  = int(data['from_year'])
        from_month = int(data['from_month'])
        n_months   = int(data.get('n_months', current_app.config.get('FORECAST_MONTHS', 12)))

        prediction_service = PredictionService(current_app.config)
        result = prediction_service.predict_next_n_months(from_year, from_month, n_months)

        return jsonify(result)

    except Exception as e:
        return jsonify({'success': False, 'message': str(e)}), 400


@admin.route('/predictions/generate-batch', methods=['POST'])
@admin_required
def generate_batch_predictions():
    """Generate predictions for multiple months"""
    try:
        data = request.get_json()
        year = int(data['year'])
        months = data.get('months', [])  # List of month numbers
        
        prediction_service = PredictionService(current_app.config)
        
        results = []
        for month in months:
            result = prediction_service.predict_all_regencies(year, int(month))
            results.append({
                'year': year,
                'month': month,
                'result': result
            })
        
        total_success = sum(r['result']['success'] for r in results)
        total_predictions = sum(len(r['result'].get('predictions', [])) for r in results)
        
        return jsonify({
            'success': True,
            'total_predictions': total_predictions,
            'months_processed': len(results),
            'results': results,
            'message': f'Generated {total_predictions} predictions for {len(results)} months'
        })
        
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)}), 400


@admin.route('/predictions/delete', methods=['DELETE'])
@admin_required
def delete_predictions():
    """Delete all predictions for a given year/month"""
    try:
        from ..models import Prediction
        data = request.get_json()
        year  = int(data['year'])
        month = int(data['month'])

        deleted = Prediction.query.filter_by(year=year, month=month).delete()
        db.session.commit()

        return jsonify({
            'success': True,
            'message': f'Deleted {deleted} prediction(s) for {year}-{month:02d}'
        })

    except Exception as e:
        db.session.rollback()
        return jsonify({'success': False, 'message': str(e)}), 400


@admin.route('/predictions/export')
@admin_required
def export_predictions():
    """Export all predictions to CSV"""
    try:
        from ..models import Prediction
        
        predictions = Prediction.query.order_by(
            Prediction.year.desc(),
            Prediction.month.desc()
        ).all()
        
        records = []
        for pred in predictions:
            records.append({
                'Year': pred.year,
                'Month': pred.month,
                'Region': pred.regency.name,
                'Predicted_Cases': pred.predicted_cases,
                'Zero_Probability': pred.zero_probability,
                'Confidence_Lower': pred.confidence_lower,
                'Confidence_Upper': pred.confidence_upper,
                'Risk_Level': pred.risk_level,
                'Actual_Cases': pred.actual_cases,
                'Model_Version': pred.model_version,
                'Prediction_Date': pred.prediction_date.strftime('%Y-%m-%d') if pred.prediction_date else ''
            })
        
        df = pd.DataFrame(records)
        export_path = os.path.join(
            current_app.config['PROCESSED_DATA_FOLDER'],
            f'predictions_export_{datetime.now().strftime("%Y%m%d_%H%M%S")}.csv'
        )
        df.to_csv(export_path, index=False)
        
        return send_file(export_path, as_attachment=True)
        
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)}), 400


RISK_RECOMMENDATIONS = {
    'id': {
        'no_alert': [
            "Lanjutkan inspeksi rutin dan eliminasi tempat perkembangbiakan nyamuk (3M Plus)",
            "Pertahankan edukasi kesehatan masyarakat rutin tentang pencegahan demam berdarah",
            "Pastikan pemantauan mingguan terhadap potensi tempat perkembangbiakan",
            "Jaga surveilans vektor tetap aktif melalui program Jumantik",
        ],
        'alert': [
            "Prediksi kasus melebihi ambang batas endemik — segera aktifkan respons wabah",
            "Segera laksanakan fogging terarah di area terdampak dan sekitarnya",
            "Kerahkan tim respons cepat untuk penemuan kasus aktif dan pelacakan kontak",
            "Pastikan ketersediaan darah dan trombosit yang memadai di rumah sakit setempat",
            "Keluarkan peringatan kesehatan masyarakat melalui semua saluran media yang tersedia",
            "Koordinasikan dengan pemerintah daerah dan dinas kesehatan provinsi",
            "Eskalasi ke status KLB jika jumlah kasus terus meningkat",
        ],
    },
    'en': {
        'no_alert': [
            "Continue regular inspection and elimination of mosquito breeding sites (3M Plus)",
            "Maintain routine community health education on dengue prevention",
            "Ensure weekly monitoring of potential breeding sites",
            "Keep vector surveillance active through Jumantik program",
        ],
        'alert': [
            "Predicted cases exceed endemic threshold — activate outbreak response immediately",
            "Implement targeted fogging in affected and surrounding areas",
            "Deploy rapid response teams for active case finding and contact tracing",
            "Ensure adequate blood and platelet supplies at local hospitals",
            "Issue public health alerts through all available media channels",
            "Coordinate with local government and provincial health office",
            "Escalate to outbreak status if case count continues to rise",
        ],
    },
}

_MONTH_KEYS = ['january','february','march','april','may','june',
               'july','august','september','october','november','december']


def _build_regency_forecast(regency):
    """Build full 3-month forecast data for a single regency."""
    from sqlalchemy import func as _func

    latest_case = DengueCase.query.filter_by(regency_id=regency.id)\
        .order_by(DengueCase.year.desc(), DengueCase.month.desc()).first()
    if latest_case:
        latest_year, latest_month = latest_case.year, latest_case.month
    else:
        now = datetime.now()
        latest_year, latest_month = now.year, now.month

    forecast_months = []
    py, pm = latest_year, latest_month
    for _ in range(current_app.config.get('FORECAST_MONTHS', 12)):
        pm += 1
        if pm > 12:
            pm = 1
            py += 1

        pred = Prediction.query.filter_by(regency_id=regency.id, year=py, month=pm).first()
        climate = ClimateData.query.filter_by(regency_id=regency.id, year=py - 1, month=pm).first()
        ndvi = NDVIData.query.filter_by(regency_id=regency.id, year=py - 1, month=pm).first()
        last_year_case = DengueCase.query.filter_by(regency_id=regency.id, year=py - 1, month=pm).first()
        prev_pm = pm - 1 if pm > 1 else 12
        prev_py = py if pm > 1 else py - 1
        prev_case = DengueCase.query.filter_by(regency_id=regency.id, year=prev_py, month=prev_pm).first()

        prov_total = db.session.query(_func.sum(Prediction.predicted_cases)).filter(
            Prediction.year == py, Prediction.month == pm).scalar()
        prov_count = db.session.query(_func.count(Prediction.id)).filter(
            Prediction.year == py, Prediction.month == pm).scalar()
        prov_avg = round(float(prov_total) / prov_count, 1) if (prov_total and prov_count) else None

        lang = get_lang()
        _t = make_t(lang)
        if pred:
            recommendations = RISK_RECOMMENDATIONS.get(lang, RISK_RECOMMENDATIONS['en']).get(pred.risk_level, [])
            yoy = round(((pred.predicted_cases - last_year_case.cases) / last_year_case.cases) * 100, 1) \
                if (last_year_case and last_year_case.cases > 0) else None
            mom = round(((pred.predicted_cases - prev_case.cases) / prev_case.cases) * 100, 1) \
                if (prev_case and prev_case.cases > 0) else None
            explanation = _risk_explanation_admin(pred.predicted_cases, last_year_case, climate, ndvi, lang)
            regional    = _regional_analysis_admin(regency.name, pred.predicted_cases, prov_avg, last_year_case, lang)
        else:
            recommendations = []
            yoy = mom = explanation = regional = None

        forecast_months.append({
            'year': py, 'month': pm,
            'month_name': _t('month.' + _MONTH_KEYS[pm - 1]),
            'prediction': pred, 'climate': climate, 'ndvi': ndvi,
            'last_year_cases': last_year_case.cases if last_year_case else None,
            'prev_cases': prev_case.cases if prev_case else None,
            'prov_avg': prov_avg,
            'yoy_change': yoy, 'mom_change': mom,
            'recommendations': recommendations,
            'explanation': explanation,
            'regional_analysis': regional,
        })

    # All forecast months for the chart and summary table; the first few for the cards and badge
    forecast_table_months = forecast_months
    forecast_months = forecast_months[:current_app.config.get('FORECAST_CARD_MONTHS', 3)]

    risk_counts = {'alert': 0, 'no_alert': 0}
    for fm in forecast_months:
        if fm['prediction']:
            rl = fm['prediction'].risk_level
            risk_counts[rl] = risk_counts.get(rl, 0) + 1

    risk_level = 'alert' if risk_counts.get('alert', 0) > 0 else \
                 ('no_alert' if risk_counts.get('no_alert', 0) > 0 else None)

    import numpy as _np

    recent_cases = DengueCase.query.filter_by(regency_id=regency.id)\
        .order_by(DengueCase.year.desc(), DengueCase.month.desc()).limit(current_app.config.get('TREND_ACTUAL_MONTHS', 12)).all()
    monthly_trend = [{'month': f"{c.year}-{c.month:02d}", 'cases': c.cases} for c in reversed(recent_cases)]
    prediction_trend = [
        {'month': f"{fm['year']}-{fm['month']:02d}",
         'cases': round(float(fm['prediction'].predicted_cases), 1) if fm['prediction'] else None}
        for fm in forecast_table_months
    ]

    # Threshold (mean + 1.25 SD) for every month on the chart (historical + forecast)
    # Uses only same-month data from 2021 up to year-1 (exclusive of target year).
    threshold_trend = []
    for item in monthly_trend:
        parts = item['month'].split('-')
        year_of_item = int(parts[0])
        month_of_year = int(parts[1])
        hist_vals = db.session.query(DengueCase.cases).filter(
            DengueCase.regency_id == regency.id,
            DengueCase.month == month_of_year,
            DengueCase.year >= 2021,
            DengueCase.year <= year_of_item - 1
        ).all()
        vals = [r.cases for r in hist_vals if r.cases is not None]
        if len(vals) >= 2:
            hm = float(_np.mean(vals))
            hs = float(_np.std(vals, ddof=1))
            threshold_trend.append(round(hm + 1.25 * hs, 1))
        elif vals:
            threshold_trend.append(round(float(vals[0]), 1))
        else:
            threshold_trend.append(None)
    for fm in forecast_table_months:
        pred = fm['prediction']
        if pred and pred.alert_threshold is not None:
            threshold_trend.append(round(float(pred.alert_threshold), 1))
        else:
            threshold_trend.append(None)

    return {
        'regency': regency,
        'latest_year': latest_year,
        'latest_month': latest_month,
        'forecast_months': forecast_months,
        'forecast_table_months': forecast_table_months,
        'risk_counts': risk_counts,
        'risk_level': risk_level,
        'monthly_trend': attach_predictions(regency.id, monthly_trend),
        'prediction_trend': prediction_trend,
        'threshold_trend': threshold_trend,
    }


@admin.route('/risk-monitor')
@admin_required
def risk_monitor():
    """Provincial risk monitor overview — compact card per regency"""
    regencies = Regency.query.filter_by(is_active=True).order_by(Regency.id).all()
    regency_forecasts = []

    for regency in regencies:
        latest_case = DengueCase.query.filter_by(regency_id=regency.id)\
            .order_by(DengueCase.year.desc(), DengueCase.month.desc()).first()
        if latest_case:
            latest_year, latest_month = latest_case.year, latest_case.month
        else:
            now = datetime.now()
            latest_year, latest_month = now.year, now.month

        # Only need 3-month risk summary + trend for overview
        _t_rm = make_t(get_lang())
        forecast_months_summary = []
        py, pm = latest_year, latest_month
        for _ in range(current_app.config.get('FORECAST_MONTHS', 12)):
            pm += 1
            if pm > 12:
                pm = 1
                py += 1
            pred = Prediction.query.filter_by(regency_id=regency.id, year=py, month=pm).first()
            forecast_months_summary.append({
                'year': py, 'month': pm,
                'month_name': _t_rm('month.' + _MONTH_KEYS[pm - 1]),
                'prediction': pred,
            })

        forecast_months_all = forecast_months_summary
        forecast_months_summary = forecast_months_summary[:current_app.config.get('FORECAST_CARD_MONTHS', 3)]

        risk_counts = {'alert': 0, 'no_alert': 0}
        for fm in forecast_months_summary:
            if fm['prediction']:
                rl = fm['prediction'].risk_level
                risk_counts[rl] = risk_counts.get(rl, 0) + 1

        risk_level = 'alert' if risk_counts.get('alert', 0) > 0 else \
                     ('no_alert' if risk_counts.get('no_alert', 0) > 0 else None)

        import numpy as _np_rm
        recent_cases = DengueCase.query.filter_by(regency_id=regency.id)\
            .order_by(DengueCase.year.desc(), DengueCase.month.desc()).limit(current_app.config.get('TREND_ACTUAL_MONTHS', 12)).all()
        monthly_trend = [{'month': f"{c.year}-{c.month:02d}", 'cases': c.cases} for c in reversed(recent_cases)]
        prediction_trend = [
            {'month': f"{fm['year']}-{fm['month']:02d}",
             'cases': round(float(fm['prediction'].predicted_cases), 1) if fm['prediction'] else None}
            for fm in forecast_months_all
        ]

        threshold_trend = []
        for item in monthly_trend:
            parts = item['month'].split('-')
            yoi, moi = int(parts[0]), int(parts[1])
            hist_vals = db.session.query(DengueCase.cases).filter(
                DengueCase.regency_id == regency.id,
                DengueCase.month == moi,
                DengueCase.year >= 2021,
                DengueCase.year <= yoi - 1
            ).all()
            vals = [r.cases for r in hist_vals if r.cases is not None]
            if len(vals) >= 2:
                hm = float(_np_rm.mean(vals))
                hs = float(_np_rm.std(vals, ddof=1))
                threshold_trend.append(round(hm + 1.25 * hs, 1))
            elif vals:
                threshold_trend.append(round(float(vals[0]), 1))
            else:
                threshold_trend.append(None)
        for fm in forecast_months_all:
            pred_t = fm['prediction']
            if pred_t and pred_t.alert_threshold is not None:
                threshold_trend.append(round(float(pred_t.alert_threshold), 1))
            else:
                threshold_trend.append(None)

        regency_forecasts.append({
            'regency': regency,
            'latest_year': latest_year,
            'latest_month': latest_month,
            'forecast_months': forecast_months_summary,
            'risk_counts': risk_counts,
            'risk_level': risk_level,
            'monthly_trend': attach_predictions(regency.id, monthly_trend),
            'prediction_trend': prediction_trend,
            'threshold_trend': threshold_trend,
        })

    province_risk = {'alert': 0, 'no_alert': 0}
    for rf in regency_forecasts:
        if rf['risk_level']:
            province_risk[rf['risk_level']] = province_risk.get(rf['risk_level'], 0) + 1

    _t_rm = make_t(get_lang())
    return render_template('admin/risk_monitor.html',
                           regency_forecasts=regency_forecasts,
                           province_risk=province_risk,
                           month_names=[_t_rm('month.' + k) for k in _MONTH_KEYS])


@admin.route('/risk-monitor/<int:regency_id>')
@admin_required
def risk_monitor_detail(regency_id):
    """Full 3-month risk analysis for a single regency"""
    regency = Regency.query.get_or_404(regency_id)
    rf = _build_regency_forecast(regency)
    _t_rmd = make_t(get_lang())
    return render_template('admin/risk_monitor_detail.html',
                           rf=rf,
                           month_names=[_t_rmd('month.' + k) for k in _MONTH_KEYS])


# ============================================================
# USER MANAGEMENT
# ============================================================

VALID_ROLES = ('admin', 'health_district', 'guest')


@admin.route('/users')
@admin_required
def users_management():
    """User management interface: list, add, edit, deactivate accounts"""
    users = User.query.order_by(User.created_at.desc()).all()
    regencies = Regency.query.filter_by(is_active=True).order_by(Regency.name).all()
    return render_template('admin/users.html',
                           users=users,
                           regencies=regencies,
                           valid_roles=VALID_ROLES)


@admin.route('/users/add', methods=['POST'])
@admin_required
def add_user():
    """Create a new login account"""
    try:
        data = request.get_json()
        username = (data.get('username') or '').strip()
        email    = (data.get('email') or '').strip()
        password = data.get('password') or ''
        role     = data.get('role') or ''
        regency  = (data.get('regency') or '').strip() or None

        if not username or not email or not password or not role:
            return jsonify({'success': False, 'message': 'Username, email, password, and role are required'}), 400

        if role not in VALID_ROLES:
            return jsonify({'success': False, 'message': f'Invalid role: {role}'}), 400

        if len(password) < 6:
            return jsonify({'success': False, 'message': 'Password must be at least 6 characters'}), 400

        if role == 'health_district' and not regency:
            return jsonify({'success': False, 'message': 'Regency is required for health district accounts'}), 400

        if User.query.filter_by(username=username).first():
            return jsonify({'success': False, 'message': 'Username already exists'}), 400

        if User.query.filter_by(email=email).first():
            return jsonify({'success': False, 'message': 'Email already registered'}), 400

        user = User(
            username=username,
            email=email,
            role=role,
            regency=regency if role == 'health_district' else None,
            is_active=True
        )
        user.set_password(password)
        db.session.add(user)
        db.session.commit()

        return jsonify({'success': True, 'message': f'User "{username}" created successfully', 'user_id': user.id})

    except Exception as e:
        db.session.rollback()
        return jsonify({'success': False, 'message': str(e)}), 400


@admin.route('/users/<int:user_id>/edit', methods=['PATCH'])
@admin_required
def edit_user(user_id):
    """Edit an existing account's username, email, role, regency, or active status"""
    try:
        user = User.query.get_or_404(user_id)
        data = request.get_json()

        if 'username' in data:
            username = data['username'].strip()
            if not username:
                return jsonify({'success': False, 'message': 'Username cannot be empty'}), 400
            existing = User.query.filter(User.username == username, User.id != user_id).first()
            if existing:
                return jsonify({'success': False, 'message': 'Username already taken by another account'}), 400
            user.username = username

        if 'email' in data:
            email = data['email'].strip()
            existing = User.query.filter(User.email == email, User.id != user_id).first()
            if existing:
                return jsonify({'success': False, 'message': 'Email already registered to another account'}), 400
            user.email = email

        if 'role' in data:
            role = data['role']
            if role not in VALID_ROLES:
                return jsonify({'success': False, 'message': f'Invalid role: {role}'}), 400
            if role == 'health_district' and not (data.get('regency') or user.regency):
                return jsonify({'success': False, 'message': 'Regency is required for health district accounts'}), 400
            if user.id == current_user.id and user.role == 'admin' and role != 'admin' \
                    and User.query.filter_by(role='admin', is_active=True).count() <= 1:
                return jsonify({'success': False, 'message': 'Cannot change role: you are the last active admin'}), 400
            user.role = role
            user.regency = (data.get('regency') or user.regency) if role == 'health_district' else None

        if 'is_active' in data:
            if user.id == current_user.id and not data['is_active']:
                return jsonify({'success': False, 'message': 'You cannot deactivate your own account'}), 400
            user.is_active = bool(data['is_active'])

        db.session.commit()
        return jsonify({'success': True, 'message': f'User "{user.username}" updated successfully'})

    except Exception as e:
        db.session.rollback()
        return jsonify({'success': False, 'message': str(e)}), 400


@admin.route('/users/<int:user_id>/reset-password', methods=['POST'])
@admin_required
def reset_user_password(user_id):
    """Set a new password for an account"""
    try:
        user = User.query.get_or_404(user_id)
        data = request.get_json()
        password = data.get('password') or ''

        if len(password) < 6:
            return jsonify({'success': False, 'message': 'Password must be at least 6 characters'}), 400

        user.set_password(password)
        db.session.commit()
        return jsonify({'success': True, 'message': f'Password reset for "{user.username}"'})

    except Exception as e:
        db.session.rollback()
        return jsonify({'success': False, 'message': str(e)}), 400


@admin.route('/users/<int:user_id>', methods=['DELETE'])
@admin_required
def delete_user(user_id):
    """Permanently delete an account"""
    try:
        user = User.query.get_or_404(user_id)

        if user.id == current_user.id:
            return jsonify({'success': False, 'message': 'You cannot delete your own account'}), 400

        if user.role == 'admin' and User.query.filter_by(role='admin', is_active=True).count() <= 1:
            return jsonify({'success': False, 'message': 'Cannot delete the last active admin account'}), 400

        username = user.username
        db.session.delete(user)
        db.session.commit()
        return jsonify({'success': True, 'message': f'User "{username}" deleted'})

    except Exception as e:
        db.session.rollback()
        return jsonify({'success': False, 'message': str(e)}), 400


def _risk_explanation_admin(predicted_cases, last_year_case, climate, ndvi, lang='id'):
    if lang == 'en':
        parts = [f"The AI model predicts {predicted_cases:.0f} dengue cases for this month."]
        if last_year_case and last_year_case.cases > 0:
            chg = ((predicted_cases - last_year_case.cases) / last_year_case.cases) * 100
            if chg > 20:
                parts.append(f"This is {chg:.0f}% higher than the same month last year "
                             f"({last_year_case.cases} cases), indicating an elevated risk trend.")
            elif chg < -20:
                parts.append(f"This is {abs(chg):.0f}% lower than the same month last year "
                             f"({last_year_case.cases} cases), suggesting improving conditions.")
            else:
                parts.append(f"This is comparable to the same month last year ({last_year_case.cases} cases).")
        env = []
        if climate:
            if climate.temperature_avg and 25 <= climate.temperature_avg <= 30:
                env.append(f"temperature ({climate.temperature_avg:.1f}°C) in the optimal range for mosquito breeding")
            if climate.precipitation_total and climate.precipitation_total > 100:
                env.append(f"high rainfall ({climate.precipitation_total:.0f} mm) creating breeding sites")
            elif climate.precipitation_total and climate.precipitation_total > 50:
                env.append(f"moderate rainfall ({climate.precipitation_total:.0f} mm)")
            if climate.humidity and climate.humidity > 80:
                env.append(f"high humidity ({climate.humidity:.0f}%) favouring mosquito survival")
        if ndvi and ndvi.ndvi_value and ndvi.ndvi_value > 0.4:
            env.append(f"dense vegetation (NDVI {ndvi.ndvi_value:.3f}) providing larval habitat")
        if env:
            parts.append("Contributing environmental factors: " + "; ".join(env) + ".")
        elif not climate:
            parts.append("Environmental context is based on the same calendar month from the previous year.")
    else:
        parts = [f"Model AI memprediksi {predicted_cases:.0f} kasus demam berdarah untuk bulan ini."]
        if last_year_case and last_year_case.cases > 0:
            chg = ((predicted_cases - last_year_case.cases) / last_year_case.cases) * 100
            if chg > 20:
                parts.append(f"Angka ini {chg:.0f}% lebih tinggi dibanding bulan yang sama tahun lalu "
                             f"({last_year_case.cases} kasus), mengindikasikan tren risiko yang meningkat.")
            elif chg < -20:
                parts.append(f"Angka ini {abs(chg):.0f}% lebih rendah dibanding bulan yang sama tahun lalu "
                             f"({last_year_case.cases} kasus), menunjukkan kondisi yang membaik.")
            else:
                parts.append(f"Angka ini sebanding dengan bulan yang sama tahun lalu ({last_year_case.cases} kasus).")
        env = []
        if climate:
            if climate.temperature_avg and 25 <= climate.temperature_avg <= 30:
                env.append(f"suhu ({climate.temperature_avg:.1f}°C) dalam rentang optimal untuk perkembangbiakan nyamuk")
            if climate.precipitation_total and climate.precipitation_total > 100:
                env.append(f"curah hujan tinggi ({climate.precipitation_total:.0f} mm) menciptakan tempat perkembangbiakan")
            elif climate.precipitation_total and climate.precipitation_total > 50:
                env.append(f"curah hujan sedang ({climate.precipitation_total:.0f} mm)")
            if climate.humidity and climate.humidity > 80:
                env.append(f"kelembaban tinggi ({climate.humidity:.0f}%) mendukung kelangsungan hidup nyamuk")
        if ndvi and ndvi.ndvi_value and ndvi.ndvi_value > 0.4:
            env.append(f"vegetasi lebat (NDVI {ndvi.ndvi_value:.3f}) menyediakan habitat larva")
        if env:
            parts.append("Faktor lingkungan yang berkontribusi: " + "; ".join(env) + ".")
        elif not climate:
            parts.append("Konteks lingkungan didasarkan pada bulan kalender yang sama dari tahun sebelumnya.")
    return " ".join(parts)


def _regional_analysis_admin(regency_name, predicted_cases, prov_avg, last_year_case, lang='id'):
    if lang == 'en':
        parts = [f"{regency_name} is forecast at {predicted_cases:.0f} cases."]
        if prov_avg:
            ratio = predicted_cases / prov_avg
            if ratio > 1.2:
                parts.append(f"This is {((ratio-1)*100):.0f}% above the DIY provincial average "
                             f"({prov_avg:.0f} cases), indicating a higher-than-average burden.")
            elif ratio < 0.8:
                parts.append(f"This is {((1-ratio)*100):.0f}% below the DIY provincial average "
                             f"({prov_avg:.0f} cases), suggesting relatively lower risk.")
            else:
                parts.append(f"This aligns with the DIY provincial average of {prov_avg:.0f} cases.")
        if last_year_case:
            parts.append(f"For reference, the same month last year recorded {last_year_case.cases} actual cases.")
    else:
        parts = [f"{regency_name} diprakirakan mencapai {predicted_cases:.0f} kasus."]
        if prov_avg:
            ratio = predicted_cases / prov_avg
            if ratio > 1.2:
                parts.append(f"Angka ini {((ratio-1)*100):.0f}% di atas rata-rata provinsi DIY "
                             f"({prov_avg:.0f} kasus), mengindikasikan beban yang lebih tinggi dari rata-rata.")
            elif ratio < 0.8:
                parts.append(f"Angka ini {((1-ratio)*100):.0f}% di bawah rata-rata provinsi DIY "
                             f"({prov_avg:.0f} kasus), menunjukkan risiko yang relatif lebih rendah.")
            else:
                parts.append(f"Angka ini sejalan dengan rata-rata provinsi DIY sebesar {prov_avg:.0f} kasus.")
        if last_year_case:
            parts.append(f"Sebagai referensi, bulan yang sama tahun lalu mencatat {last_year_case.cases} kasus aktual.")
    return " ".join(parts)


# Import pandas for exports
import pandas as pd
