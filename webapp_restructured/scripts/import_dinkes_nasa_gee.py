"""
Replace the webapp's data with DINKES cases, NASA POWER climate and GEE NDVI.

    python scripts/import_dinkes_nasa_gee.py            # dry run: prints what would change
    python scripts/import_dinkes_nasa_gee.py --apply

Steps (all in one run, back up database/dengue_app.db first):
  1. Regency coordinates <- config.REGENCIES (points used for NASA POWER and to pick
     each regency's GAUL boundary for NDVI).
  2. dengue_cases: all rows deleted, then
       2021-2025 for 5 regencies from dinkes_2013_2025/5kab/data_monthly_5kab_2013_2025_DINKES.xlsx
         (data_source='dinkes'). Months DINKES has not reported (Gunung Kidul Dec 2025,
         Sleman Nov-Dec 2025) are filled with the same-month 2021-2024 mean x the regency's
         2025 level ratio, data_source='dinkes_imputed' (same fill as the experiments).
  3. climate_data: all rows deleted, refetched from NASA POWER for 2021-2026.
  4. ndvi_data: all rows deleted, refetched from Google Earth Engine (MOD13A3) for 2021-2026.
  5. predictions: all rows deleted (regenerate with the new model).
"""
import argparse
import os
import sys

import pandas as pd

WEBAPP = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
REPO = os.path.dirname(WEBAPP)
sys.path.insert(0, WEBAPP)

CASES_5KAB = os.path.join(REPO, 'dinkes_2013_2025', '5kab', 'data_monthly_5kab_2013_2025_DINKES.xlsx')
NAME_MAP = {'BANTUL': 'KAB BANTUL', 'KULON PROGO': 'KAB KULON PROGO'}
START_YEAR, END_YEAR = 2021, 2026


def load_cases():
    df = pd.read_excel(CASES_5KAB)
    df = df.loc[:, ~df.columns.astype(str).str.startswith('Unnamed')]
    cases_col = [c for c in df.columns if 'case' in str(c).lower()][0]
    df = df.rename(columns={cases_col: 'Cases'})[['Year', 'Region', 'Month', 'Cases']]
    df['Region'] = df['Region'].str.strip().replace(NAME_MAP)
    df = df[df.Year.between(START_YEAR, 2025)].sort_values(['Region', 'Year', 'Month']).reset_index(drop=True)
    df['source'] = 'dinkes'

    # seasonal fill for unreported 2025 months
    for r, g in df.groupby('Region'):
        miss = g[g.Cases.isna()]
        if miss.empty:
            continue
        assert (miss.Year == 2025).all(), f'unexpected missing months for {r}'
        known = g[(g.Year == 2025) & g.Cases.notna()].Month.tolist()
        past = g[g.Year.between(START_YEAR, 2024)]
        ratio = (g[(g.Year == 2025) & g.Month.isin(known)].Cases.sum()
                 / past[past.Month.isin(known)].groupby('Year').Cases.sum().mean())
        for i, row in miss.iterrows():
            base = past[past.Month == row.Month].Cases.mean()
            df.loc[i, 'Cases'] = round(base * ratio)
            df.loc[i, 'source'] = 'dinkes_imputed'
            df.loc[i, 'note'] = (f'Not yet reported by DINKES. Seasonal fill: {START_YEAR}-2024 mean for this '
                                 f'month ({base:.1f}) x 2025 level ratio ({ratio:.2f}).')
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--apply', action='store_true', help='write to the database (default: dry run)')
    ap.add_argument('--skip-fetch', action='store_true', help='only update coordinates and cases')
    args = ap.parse_args()

    from app import create_app
    from app.models import db, Regency, DengueCase, ClimateData, NDVIData, Prediction
    from app.services.data_pipeline import DataPipelineService

    app = create_app('development')
    with app.app_context():
        cases = load_cases()
        regs = {r.name: r for r in Regency.query.all()}
        unknown = set(cases.Region) - set(regs)
        assert not unknown, f'regions not in DB: {unknown}'

        print('Coordinates:')
        for c in app.config['REGENCIES']:
            r = regs[c['name']]
            print(f"  {r.name}: ({r.latitude}, {r.longitude}) -> ({c['latitude']}, {c['longitude']})")
        print(f'Cases: {DengueCase.query.count()} rows -> {len(cases)} rows')
        print(cases.groupby(['Region', 'source']).agg(n=('Cases', 'size'), first=('Year', 'min'), last=('Year', 'max')))
        for _, r in cases[cases.source == 'dinkes_imputed'].iterrows():
            print(f'  imputed {r.Region} {r.Year}-{r.Month:02d}: {r.Cases:.0f}')
        print(f'Climate rows to replace: {ClimateData.query.count()}, NDVI rows: {NDVIData.query.count()}, '
              f'predictions to delete: {Prediction.query.count()}')
        if not args.apply:
            print('\nDry run. Re-run with --apply to write.')
            return

        for c in app.config['REGENCIES']:
            regs[c['name']].latitude, regs[c['name']].longitude = c['latitude'], c['longitude']
        DengueCase.query.delete()
        for _, r in cases.iterrows():
            db.session.add(DengueCase(regency_id=regs[r.Region].id, year=int(r.Year), month=int(r.Month),
                                      cases=int(r.Cases), data_source=r.source,
                                      notes=r.get('note') if isinstance(r.get('note'), str) else None))
        Prediction.query.delete()
        db.session.commit()
        print(f'Saved {DengueCase.query.count()} case rows; predictions cleared.')

        if args.skip_fetch:
            return
        pipe = DataPipelineService(app.config)
        ClimateData.query.delete()
        db.session.commit()
        res = pipe.fetch_climate_range(START_YEAR, END_YEAR)
        print(f"NASA POWER: {res['success']} months saved, {res['skipped_months']} not published, errors {res['errors']}")

        NDVIData.query.delete()
        db.session.commit()
        res = pipe.fetch_ndvi_range((START_YEAR, 1), (END_YEAR, 12))
        print(f"GEE NDVI: {res['success']} months saved, {res['imputed']} interpolated, "
              f"failed {res['failed']}, last month {res.get('months', ['-'])[-1]}, errors {res['errors'][:3]}")


if __name__ == '__main__':
    main()
