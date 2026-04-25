"""
DAG ETL — Extraction, Transformation, Chargement vers PostgreSQL
Planification : tous les jours à minuit + déclenchement manuel
En cas d'échec : le pipeline s'arrête (pas de retry)
"""

from airflow import DAG
from airflow.providers.standard.operators.python import PythonOperator
from datetime import datetime

import pandas as pd
import numpy as np
from sqlalchemy import create_engine
import os
from urllib.parse import quote_plus
import logging
from dotenv import load_dotenv



# ============================================================
# CONFIGURATION
# ============================================================

load_dotenv()  # charge le fichier .env

DB_USER = os.getenv("DB_USER")
DB_PASSWORD = quote_plus(os.getenv("DB_PASSWORD"))
DB_HOST = os.getenv("DB_HOST")
DB_PORT = os.getenv("DB_PORT")
DB_NAME = os.getenv("DB_NAME")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_RAW_PATH = os.path.join(BASE_DIR, "Donnes_non_propres")
DATA_CLEAN_PATH = os.path.join(BASE_DIR, "Donnees_chargees")

# ============================================================
# FONCTIONS ETL
# ============================================================


# ── EXTRACTION ──────────────────────────────────────────────

def extract(**context):
    """Charge les 4 fichiers CSV bruts"""
    matieres    = pd.read_csv(f"{DATA_RAW_PATH}/Dirty-matieres.csv")
    students    = pd.read_csv(f"{DATA_RAW_PATH}/Dirty-students.csv")
    professeurs = pd.read_csv(f"{DATA_RAW_PATH}/Dirty-profs.csv")
    notes       = pd.read_csv(f"{DATA_RAW_PATH}/notes-dirty.csv")

    # Sauvegarder en CSV intermédiaire pour passage entre tâches
    import os
    os.makedirs(DATA_CLEAN_PATH, exist_ok=True)
    matieres.to_csv(f"{DATA_CLEAN_PATH}/raw_matieres.csv",    index=False)
    students.to_csv(f"{DATA_CLEAN_PATH}/raw_students.csv",    index=False)
    professeurs.to_csv(f"{DATA_CLEAN_PATH}/raw_professeurs.csv", index=False)
    notes.to_csv(f"{DATA_CLEAN_PATH}/raw_notes.csv",          index=False)

    logging.info(f"✅ Extraction OK — matieres:{len(matieres)} | students:{len(students)} | professeurs:{len(professeurs)} | notes:{len(notes)}")


# ── TRANSFORMATION ───────────────────────────────────────────

def transform_matieres(**context):
    df = pd.read_csv(f"{DATA_CLEAN_PATH}/raw_matieres.csv")

    df.columns = df.columns.str.strip()
    cols = ["id_matiere", "credit", "semestre", "matricule_prof"]
    for col in cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.drop(index=[4, 30], errors='ignore').reset_index(drop=True)
    df["id_matiere"]      = df["id_matiere"].fillna(102)
    df["credit"]          = df["credit"].fillna(10)
    df["matricule_prof"]  = df["matricule_prof"].fillna(10)

    for col in cols:
        df[col] = pd.to_numeric(df[col]).astype(int)

    df.drop_duplicates(keep='first', inplace=True)
    df.to_csv(f"{DATA_CLEAN_PATH}/matieres.csv", index=False)
    logging.info(f"✅ Transform matieres OK — {df.shape}")


def transform_students(**context):
    df = pd.read_csv(f"{DATA_CLEAN_PATH}/raw_students.csv")

    df.columns = df.columns.str.strip()
    df["matricule_etu"] = pd.to_numeric(df["matricule_etu"], errors="coerce").astype("Int64")
    df = df.drop(index=[97], errors='ignore').reset_index(drop=True)

    df["matricule_etu"] = df["matricule_etu"].fillna(104)
    df["email"]         = df["email"].fillna("No email")
    df["adresse"]       = df["adresse"].fillna("No adresse")
    df["telephone"]     = df["telephone"].fillna("No telephone")

    df.drop_duplicates(keep='first', inplace=True)
    df.to_csv(f"{DATA_CLEAN_PATH}/students.csv", index=False)
    logging.info(f"✅ Transform students OK — {df.shape}")


def transform_professeurs(**context):
    df = pd.read_csv(f"{DATA_CLEAN_PATH}/raw_professeurs.csv")

    df["matricule_prof"] = pd.to_numeric(df["matricule_prof"], errors="coerce").astype("Int64")
    df = df.drop(index=[4], errors='ignore').reset_index(drop=True)
    df.drop_duplicates(keep='first', inplace=True)

    df["matricule_prof"] = df["matricule_prof"].fillna(7)
    df["email"]          = df["email"].fillna("No email")
    df["specialite"]     = df["specialite"].str.strip("*")

    df.to_csv(f"{DATA_CLEAN_PATH}/professeurs.csv", index=False)
    logging.info(f"✅ Transform professeurs OK — {df.shape}")


def transform_notes(**context):
    df = pd.read_csv(f"{DATA_CLEAN_PATH}/raw_notes.csv")

    df["note"] = pd.to_numeric(df["note"], errors="coerce").abs()
    df["note"] = np.ceil(df["note"]).astype("Int64")

    moyenne = int(np.ceil(df["note"].mean()))
    df["note"] = df["note"].fillna(moyenne).astype("Int64")


    df.to_csv(f"{DATA_CLEAN_PATH}/notes.csv", index=False)
    logging.info(f"✅ Transform notes OK — {df.shape}")


# ── CHARGEMENT ───────────────────────────────────────────────


def load(**context):
    logging.info("Début chargement PostgreSQL")

    engine = create_engine(
        f"postgresql+psycopg2://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}"
    )

    tables = {
        "matieres":    pd.read_csv(f"{DATA_CLEAN_PATH}/matieres.csv"),
        "students":    pd.read_csv(f"{DATA_CLEAN_PATH}/students.csv"),
        "professeurs": pd.read_csv(f"{DATA_CLEAN_PATH}/professeurs.csv"),
        "notes":       pd.read_csv(f"{DATA_CLEAN_PATH}/notes.csv"),
    }

    for table_name, df in tables.items():
        try:
            df.to_sql(
                table_name,
                engine,
                if_exists='append',
                index=False,
                chunksize=1000,
                method='multi'
            )
            logging.info(f"{table_name} chargé ({len(df)} lignes)")
        except Exception as e:
            logging.error(f"Erreur {table_name}: {e}")
            raise

    engine.dispose()
    logging.info("Chargement terminé")


# ============================================================
# DÉFINITION DU DAG
# ============================================================

default_args = {
    "owner": "sous_groupe_1",
    "depends_on_past": False,       # Chaque exécution est indépendante
    "retries": 0,                   # Aucun retry → arrêt immédiat en cas d'échec
    "email_on_failure": False,
    "email_on_retry": False,
}

with DAG(
    dag_id="etl_pipeline_postgresql",
    description="Pipeline ETL : CSV bruts → nettoyage → PostgreSQL",
    default_args=default_args,
    start_date=datetime(2024, 1, 1),
    schedule="0 0 * * *",  # Tous les jours à minuit (+ manuel via UI)
    catchup=False,                  # Ne pas rejouer les exécutions passées
    tags=["etl", "postgresql", "sous_groupe_1"],
) as dag:

    t_extract = PythonOperator(
        task_id="extraction",
        python_callable=extract,
    )

    t_transform_matieres = PythonOperator(
        task_id="transformation_matieres",
        python_callable=transform_matieres,
    )

    t_transform_students = PythonOperator(
        task_id="transformation_students",
        python_callable=transform_students,
    )

    t_transform_professeurs = PythonOperator(
        task_id="transformation_professeurs",
        python_callable=transform_professeurs,
    )

    t_transform_notes = PythonOperator(
        task_id="transformation_notes",
        python_callable=transform_notes,
    )

    t_load = PythonOperator(
        task_id="chargement_postgresql",
        python_callable=load,
    )

    # ── Ordre d'exécution ──────────────────────────────────
    #
    #                     ┌─ transform_matieres ───┐
    #                     ├─ transform_students ───┤
    #  extraction  ───── ─┤                        ├──  chargement_postgresql
    #                     ├─ transform_professeurs ┤
    #                     └─ transform_notes ──────┘
    #
    t_extract >> [
        t_transform_matieres,
        t_transform_students,
        t_transform_professeurs,
        t_transform_notes,
    ] >> t_load
