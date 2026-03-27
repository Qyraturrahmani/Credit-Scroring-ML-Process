import pandas as pd
from sklearn.model_selection import train_test_split
import joblib

def load_data(fname:str):
    '''
    Berisi dataset dari file CSV dan menampilkan ukuran data

    Parameters 
    ----------
    fname : str
        lokasi atau path csv yang akan dimuat

    Returns
    ----------
    data: pandas.DataFrame
        DataFrame hasil pembacaan file CSV
    '''
    data = pd.read_csv(fname)
    print(f"Data Shape : {data.shape}")
    return data

def split_input_output(data, target_col:str):
    """
    Fungsi ini memisahkan dataset menjadi data input (X) dan data target (y)

    Parameters
    ----------
    data : pandas.DataFrame
        Dataset utuh yang berisi fitur dan target
    target_col : str
        Nama kolom yang dijadikan sebagai target variable

    Returns 
    ----------
    X : pandas.DataFrame
        DataFrame yang berisi seluruh fitur (tanpa kolom target)
    y : pandas.DataFrame
        Series yang berisi nilai target
    """
    print(f"Original data shape: {data.shape}")

    X = data.drop(columns=target_col)
    y = data[target_col]

    print(f"X data shape: {X.shape}")
    print(f"y data shape: {y.shape}")

    return X,y

def split_train_test(X, y, test_size : float, random_state=None):
    '''
    Membagi dataset input (X) dan target (y) menjadi data train dan data test dengan stratifikasi berdasarkan target.

    Parameters
    ----------
    X : pandas.DataFrame
        Dataframe yang berisi fitur (input variables)
    y : pandas.Series
        DataFrame yang berisi target variable
    test_size : float
        Proporsi data yang digunakan sebagai data uji
    random_state  : int or None, dafault=None
        Nilai random state untuk memastikan hasil split yang konsisten

    Returns
    ---------
    X_train : pandas.DataFrame
        DataFrame fitur untuk data train
    X_test : pandas.DataFrame
        DataFrame firur untuk data test
    y_train : pandas.Series
        Series target untuk data train
    y_test : pandas.Series
        Series target untuk data test
    '''
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state
    )

    print(f"X train shape: {X_train.shape}")
    print(f"X test shape: {X_test.shape}")
    print(f"y train shape: {y_train.shape}")
    print(f"y test shape: {y_test.shape}")

    return X_train, X_test, y_train, y_test

def serialize_data(data, path: str):
    '''
    Melakukan serialisasi objek Python dan menyimpannya ke dalam file.

    Parameters
    -----------
    data : object
        Instance atau objek Python yang ingin diserialisasi
    path : str
        Alamat atau path file tempat hasil serialisasi akan disimpan

    Returns
    ----------
    None
        Fungsi ini tidak mengembalikan nilai apapun
    '''
    joblib.dump(data,path)

def deserialize_data(path: str):
    """
    Melakukan deserialisasi objek Python dari file hasil serialisasi

    Parameters
    -----------
    path : str
        Alamat atau path tempat data hasil serialisasi disimpan

    Returns
    ----------
    data : object
        Objek Python hasil deserialisasi dari file
    """
    data = joblib.load(path)
    return data