# Energy Consumption Optimization using LP and MILP

Minimizes 24-hour energy cost across solar, wind, grid and battery,
with binary variables preventing simultaneous battery charge/discharge.

- Solver: PuLP + CBC
- Result: minimum cost $104.45 (16.3% below a no-battery baseline of $124.83)

## Run
pip install -r requirements.txt
python energy_opt.py

## Files
- energy_opt.py: model, baseline and LP-relaxation comparison, chart
- report/: full project report (12 sections)
