
import pandas as pd
import joblib

preprocessors = joblib.load("model/preprocessors.pkl")


def preprocess_data(data):

    df = pd.DataFrame([data])
    df[["education_level"]] = preprocessors['education_encoder'].transform(
        df[["education_level"]]
    )

    df[["company_size"]] = preprocessors['company_encoder'].transform(
        df[["company_size"]]
    )
    for column, encoder_name in [
        ('remote_work', 'remote_encoder'),
        ('job_title', 'job_encoder'),
        ('location', 'location_encoder')
    ]:
        encoder = preprocessors[encoder_name]

        encoded = encoder.transform(df[[column]]).toarray()

        cols = encoder.get_feature_names_out([column])

        encoded_df = pd.DataFrame(
            encoded,
            columns=cols,
            index=df.index
        )

        df = pd.concat([
            df.drop(columns=[column]),
            encoded_df
        ], axis=1)
    cols = [
        'experience_years',
        'education_level',
        'skills_count',
        'company_size',
        'certifications'
    ]

    df[cols] = preprocessors['scaler_x'].transform(df[cols])
    df = df.reindex(
        columns=preprocessors['feature_columns'],
        fill_value=0
    )

    return df

