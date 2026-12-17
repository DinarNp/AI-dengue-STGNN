"""
Train the STGNN ensemble from the database, activate it and generate predictions.
Uses the same services as the admin pages.

    python scripts/train_and_forecast.py --name "STGNN DINKES 2021-2025" \
        --train-years 2021 2025 --forecast-year 2026
"""
import argparse
import os
import sys

WEBAPP = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, WEBAPP)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', required=True)
    ap.add_argument('--train-years', nargs=2, type=int, default=[2021, 2025])
    ap.add_argument('--forecast-year', type=int, default=2026)
    ap.add_argument('--description', default='')
    args = ap.parse_args()

    from app import create_app
    from app.models import db, Prediction, User
    from app.services.training import TrainingService
    from app.services.prediction import PredictionService

    app = create_app('development')
    with app.app_context():
        admin = User.query.filter_by(role='admin').first()
        y0, y1 = args.train_years
        svc = TrainingService(app.config)
        csv = os.path.join(app.config['PROCESSED_DATA_FOLDER'], f'training_data_{y0}_{y1}.csv')
        res = svc.export_training_data(y0, y1, csv)
        print(res['message'])
        if not res['success']:
            sys.exit(1)

        res = svc.train_model(csv, args.name, admin.id if admin else None, args.description)
        print(res['message'])
        if not res['success']:
            sys.exit(1)
        print(svc.activate_model(res['model_id'])['message'])

        Prediction.query.filter_by(year=args.forecast_year).delete()
        db.session.commit()
        pred = PredictionService(app.config)
        out = pred.predict_next_n_months(args.forecast_year - 1, 12, 12)
        for m in out['results']:
            r = m['result']
            line = ', '.join(f"{p['regency']}: {p['predicted_cases']:.0f}" for p in r['predictions'])
            print(f"{m['year']}-{m['month']:02d}  {line}  {'; '.join(r['errors'])}")


if __name__ == '__main__':
    main()
