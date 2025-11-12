import pandas as pd

# Load all CSV files from the project root directory
customers = pd.read_csv('sample_data/customers.csv')
noncustomers = pd.read_csv('sample_data/noncustomers.csv')
usage_actions = pd.read_csv('sample_data/usage_actions.csv')

# Mark label
customers['is_customer'] = 1
noncustomers['is_customer'] = 0

join_key = 'id'

# Combine all companies for feature joining
companies = pd.concat([customers, noncustomers], ignore_index=True)

# Only keep those companies that appear in usage_actions
company_ids_with_usage = set(usage_actions[join_key].unique())
companies_with_usage = companies[companies[join_key].isin(company_ids_with_usage)].copy()

# Aggregate usage columns of interest: (your provided columns)
agg_cols = [
    'ACTIONS_CRM_CONTACTS', 'ACTIONS_CRM_COMPANIES', 'ACTIONS_CRM_DEALS', 'ACTIONS_EMAIL',
    'USERS_CRM_CONTACTS', 'USERS_CRM_COMPANIES', 'USERS_CRM_DEALS', 'USERS_EMAIL'
]
usage_agg = usage_actions.groupby(join_key)[agg_cols].sum().reset_index()

# Merge company info with these usage features
data_merged = pd.merge(companies_with_usage, usage_agg, how='inner', on=join_key)

# Columns to keep (from both sources)
keep_cols = [
    'ALEXA_RANK', 'EMPLOYEE_RANGE', 'INDUSTRY', 'is_customer',
    'ACTIONS_CRM_CONTACTS', 'ACTIONS_CRM_COMPANIES', 'ACTIONS_CRM_DEALS', 'ACTIONS_EMAIL',
    'USERS_CRM_CONTACTS', 'USERS_CRM_COMPANIES', 'USERS_CRM_DEALS', 'USERS_EMAIL',
    'id'  # keep id for reference (drop before modeling if needed)
]
training_data = data_merged[keep_cols]

# Save to CSV
training_data.to_csv('training_data.csv', index=False)
print(f"✓ training_data.csv created successfully with shape: {training_data.shape}")
