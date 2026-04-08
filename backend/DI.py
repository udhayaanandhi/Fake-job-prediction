import pandas as pd

def integrate_data(df_list, join_on=None):
    """
    Simple data integration step for your project.

    Parameters:
    - df_list: list of pandas DataFrames
    - join_on: column name to merge on (for horizontal integration). If None, do vertical stacking.

    Returns:
    - integrated_df: combined DataFrame
    """

    if join_on is None:
        # Vertical integration: stack rows
        integrated_df = pd.concat(df_list, ignore_index=True, sort=False)
        print("✅ Datasets stacked vertically.")
    else:
        # Horizontal integration: merge on key
        integrated_df = df_list[0]
        for df in df_list[1:]:
            integrated_df = pd.merge(integrated_df, df, on=join_on, how='left')
        print(f"✅ Datasets merged on '{join_on}'.")

    # Minimal cleaning after integration
    if 'job_id' in integrated_df.columns:
        integrated_df = integrated_df.drop_duplicates(subset=['job_id'])
    
    integrated_df = integrated_df.fillna('Not Provided')

    print("Shape after integration:", integrated_df.shape)
    return integrated_df
