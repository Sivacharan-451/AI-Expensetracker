
import sqlite3
import pandas as pd

DB_NAME = "expenses.db"


# ---------------- CREATE TABLE ----------------

def create_table():
    connection = sqlite3.connect(DB_NAME)
    cursor = connection.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS expenses (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            description TEXT NOT NULL,
            amount REAL NOT NULL,
            expense_date TEXT NOT NULL,
            category TEXT NOT NULL
        )
    """)

    connection.commit()
    connection.close()


# ---------------- ADD EXPENSE ----------------

def add_expense(description, amount, expense_date, category):
    connection = sqlite3.connect(DB_NAME)
    cursor = connection.cursor()

    cursor.execute("""
        INSERT INTO expenses
        (description, amount, expense_date, category)
        VALUES (?, ?, ?, ?)
    """, (
        description,
        amount,
        str(expense_date),
        category
    ))

    connection.commit()
    connection.close()


# ---------------- GET EXPENSES ----------------

def get_expenses():
    connection = sqlite3.connect(DB_NAME)

    query = """
        SELECT
            id AS ID,
            description AS Description,
            amount AS Amount,
            expense_date AS Date,
            category AS Category
        FROM expenses
        ORDER BY id DESC
    """

    expenses_df = pd.read_sql_query(query, connection)

    connection.close()

    return expenses_df


# ---------------- UPDATE EXPENSE ----------------

def update_expense(
    expense_id,
    description,
    amount,
    expense_date,
    category
):
    connection = sqlite3.connect(DB_NAME)
    cursor = connection.cursor()

    cursor.execute("""
        UPDATE expenses
        SET description = ?,
            amount = ?,
            expense_date = ?,
            category = ?
        WHERE id = ?
    """, (
        description,
        amount,
        str(expense_date),
        category,
        expense_id
    ))

    connection.commit()
    connection.close()


# ---------------- DELETE EXPENSE ----------------

def delete_expense(expense_id):
    connection = sqlite3.connect(DB_NAME)
    cursor = connection.cursor()

    cursor.execute("""
        DELETE FROM expenses
        WHERE id = ?
    """, (expense_id,))

    connection.commit()
    connection.close()
