import pandas as pd
from sklearn.preprocessing import OneHotEncoder

def ohe_transform(dataset, subset, prefix, ohe):
    """ 
    Function to perform One Hot Encoding transformation.

    Parameters
    ----------
    dataset : pandas.DataFrame
        Dataset to be transformed
    
    subset : str
        Column name to be encoded

    prefix : str
        Prefix for encoded columns

    ohe : OneHotEncoder 
        Trained OneHotEncoder object

    Returns
    --------
    dataset : pandas.DataFrame
        Dataset after encoding
    """

    # ========== VALIDATION ==============
    if not isinstance(dataset, pd.DataFrame):
        raise RuntimeError("ohe_transform function: dataset must be a DataFrame!")
    
    if not isinstance(ohe, OneHotEncoder):
        raise RuntimeError("ohe_transform function: ohe must be OneHotEncoder")
    
    if not isinstance(prefix, str):
        raise RuntimeError("ohe_transform function: prefix must be str!")
    
    if not isinstance(subset, str):
        raise RuntimeError("ohe_transform function: subset must be str!")
    
    # Check column existence
    try:
        list(dataset.columns).index(subset)
    except:
        raise RuntimeError(
            "ohe_transform function: subset column not found in dataset!"
        )
    print("ohe_transform function: parameters validated.")

    # ============== COPY =====================
    dataset = dataset.copy()

    # ============== BEFORE ENCODING ===============
    print(f"ohe_transform function: columns before encoding are {list(dataset.columns)}")

    # ============== CREATE COLUMN NAMES ==============
    col_names = [
        f"{prefix}_{category}"
        for category in ohe.categories_[0].tolist()
    ]

    # =============== TRANSFORM =======================
    encoded = ohe.transform(dataset[[subset]]).toarray()

    encoded_df = pd.DataFrame(
        encoded,
        columns=col_names,
        index = dataset.index
    )

    # ================= CONCAT ===========================
    dataset = pd.concat([dataset, encoded_df], axis = 1)

    # ================= DROP ORIGINAL COLUMN ================
    dataset.drop(columns=[subset], inplace=True)

    # ================= AFTER ENCODING ====================
    print(f"ohe_transform function: columns after encoding are {list(dataset.columns)}")

    return dataset