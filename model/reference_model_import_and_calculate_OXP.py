# Import libraries
import pandas as pd           # version 2.2.1
import numpy as np            # version 1.26.4
import joblib                 # version 1.3.2

# Import model
oxp_mod = joblib.load('oxaliplatin final model (fitted_model_3_240802_1_cal_xgb).pkl')  # Import pickle-formatted file

# Generate input values (function)
def oxp_df_gen(n_chemo,admin_date,prior_admin_date,wbc,baso):
    # Raw data
    raw_df = pd.DataFrame(
        {
            'n_chemo'         :[n_chemo],           # integer
            'admin_date'      :[admin_date],        # string
            'prior_admin_date':[prior_admin_date],  # string
            'wbc'             :[wbc],               # float
            'baso'            :[baso]               # float
        }
    )
    raw_df['admin_date']       = pd.to_datetime(raw_df['admin_date'])
    raw_df['prior_admin_date'] = pd.to_datetime(raw_df['prior_admin_date'])
    
    # Engineered data
    engineered_df = raw_df.copy()
    engineered_df['delta'] = (engineered_df['admin_date'] - engineered_df['prior_admin_date']).dt.days  # integer
    engineered_df['basocount'] = engineered_df['wbc'] * engineered_df['baso'] * 10                      # float
        
    # Input data (Select columns)
    col_lst = ['n_chemo','delta','basocount']
    input_df = engineered_df[col_lst]

    return input_df

# Generate input values (example)
X = oxp_df_gen(15,'2024-08-09','2023-07-20',3.2,0.1)

# Calculate probability
y_prob = oxp_mod.predict_proba(X)[0,1]

# Calculate risk scroe
y_score = np.round(y_prob*100,0).astype('int64')