
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from database import (
    create_table,
    add_expense,
    get_expenses,
    update_expense,
    delete_expense
)


# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="AI Expense Categorizer",
    page_icon="💰",
    layout="wide"
)

st.title("AI Expense Categorizer")

st.write(
    "Track your expenses and automatically categorize "
    "them using machine learning."
)


# ==================================================
# CATEGORIES
# ==================================================

categories = [
    "Food",
    "Travel",
    "Shopping",
    "Bills",
    "Entertainment"
]


# ==================================================
# TEXT PREPROCESSING
# ==================================================

def clean_text(text):
    text = str(text)
    text = text.lower()
    text = text.strip()
    return text


# ==================================================
# CREATE DATABASE TABLE
# ==================================================

create_table()


# ==================================================
# LOAD TRAINING DATA
# ==================================================

try:
    data = pd.read_csv("expenses.csv")

    required_columns = [
        "description",
        "category"
    ]

    if not all(
        column in data.columns
        for column in required_columns
    ):
        st.error(
            "expenses.csv must contain "
            "description and category columns."
        )
        st.stop()

    data = data.dropna(
        subset=["description", "category"]
    )

    data["description"] = (
        data["description"].apply(clean_text)
    )

    data["category"] = (
        data["category"]
        .astype(str)
        .str.strip()
        .str.title()
    )

    data = data[
        data["category"].isin(categories)
        & (data["description"] != "")
    ]

    if data.empty:
        st.error("No valid training data found.")
        st.stop()

except FileNotFoundError:
    st.error(
        "expenses.csv was not found "
        "in the project folder."
    )
    st.stop()


# ==================================================
# TRAIN MACHINE LEARNING MODEL
# ==================================================

X = data["description"]
y = data["category"]

model = Pipeline([
    (
        "vectorizer",
        CountVectorizer(
            ngram_range=(1, 2),
            min_df=1
        )
    ),
    (
        "classifier",
        MultinomialNB()
    )
])

model.fit(X, y)


# ==================================================
# ADD EXPENSE
# ==================================================

st.header("Add New Expense")

with st.form("add_expense_form"):

    description = st.text_input(
        "Expense Description",
        placeholder="Example: paid electricity bill"
    )

    amount = st.number_input(
        "Amount",
        min_value=0.01,
        value=100.0,
        step=10.0
    )

    expense_date = st.date_input(
        "Expense Date",
        value=pd.Timestamp.today().date()
    )

    add_button = st.form_submit_button(
        "Predict and Add Expense"
    )


if add_button:

    if description.strip() == "":
        st.error(
            "Please enter an expense description."
        )

    else:

        cleaned_description = clean_text(
            description
        )

        # Predict category
        predicted_category = model.predict(
            [cleaned_description]
        )[0]

        # Calculate confidence
        prediction_probabilities = (
            model.predict_proba(
                [cleaned_description]
            )[0]
        )

        confidence = (
            max(prediction_probabilities) * 100
        )

        # Save expense to database
        add_expense(
            description.strip(),
            amount,
            expense_date,
            predicted_category
        )

        st.success(
            f"Expense added successfully! "
            f"Predicted category: {predicted_category}"
        )

        st.info(
            f"Model confidence: {confidence:.2f}%"
        )

        st.rerun()


# ==================================================
# LOAD EXPENSES FROM DATABASE
# ==================================================

expenses_df = get_expenses()


# ==================================================
# EDIT EXPENSE
# ==================================================

st.header("Edit Expense")

if not expenses_df.empty:

    expense_ids = expenses_df["ID"].tolist()

    selected_id = st.selectbox(
        "Select Expense ID to Edit",
        expense_ids,
        key="edit_expense_id"
    )

    selected_expense = expenses_df[
        expenses_df["ID"] == selected_id
    ].iloc[0]

    with st.form("edit_expense_form"):

        edit_description = st.text_input(
            "Description",
            value=str(
                selected_expense["Description"]
            )
        )

        edit_amount = st.number_input(
            "Amount",
            min_value=0.01,
            value=float(
                selected_expense["Amount"]
            ),
            step=1.0
        )

        edit_date = st.date_input(
            "Expense Date",
            value=pd.to_datetime(
                selected_expense["Date"]
            ).date()
        )

        current_category = (
            selected_expense["Category"]
        )

        category_index = (
            categories.index(current_category)
            if current_category in categories
            else 0
        )

        edit_category = st.selectbox(
            "Category",
            categories,
            index=category_index
        )

        update_button = st.form_submit_button(
            "Update Expense"
        )

        if update_button:

            if edit_description.strip() == "":
                st.error(
                    "Description cannot be empty."
                )

            else:

                update_expense(
                    selected_id,
                    edit_description.strip(),
                    edit_amount,
                    edit_date,
                    edit_category
                )

                st.success(
                    "Expense updated successfully!"
                )

                st.rerun()

else:

    st.info(
        "No expenses available to edit."
    )


# ==================================================
# DELETE EXPENSE
# ==================================================

st.header("Delete Expense")

if not expenses_df.empty:

    delete_ids = expenses_df["ID"].tolist()

    selected_delete_id = st.selectbox(
        "Select Expense ID to Delete",
        delete_ids,
        key="delete_expense_id"
    )

    selected_delete_expense = expenses_df[
        expenses_df["ID"] == selected_delete_id
    ].iloc[0]

    st.write(
        "Description:",
        selected_delete_expense["Description"]
    )

    st.write(
        "Amount:",
        selected_delete_expense["Amount"]
    )

    confirm_delete = st.checkbox(
        "I confirm that I want to delete this expense."
    )

    if st.button("Delete Expense"):

        if confirm_delete:

            delete_expense(
                selected_delete_id
            )

            st.success(
                "Expense deleted successfully!"
            )

            st.rerun()

        else:

            st.warning(
                "Please confirm before deleting."
            )

else:

    st.info(
        "No expenses available to delete."
    )


# ==================================================
# EXPENSE DASHBOARD
# ==================================================

st.header("Expense Dashboard")

expenses_df = get_expenses()


if not expenses_df.empty:

    expenses_df["Date"] = pd.to_datetime(
        expenses_df["Date"],
        errors="coerce"
    )

    expenses_df = expenses_df.dropna(
        subset=["Date"]
    )


    # ==================================================
    # FILTERS
    # ==================================================

    st.subheader("Filter Expenses")

    filter_col1, filter_col2 = st.columns(2)

    with filter_col1:

        selected_category = st.selectbox(
            "Filter by Category",
            ["All"] + categories
        )

    with filter_col2:

        min_date = (
            expenses_df["Date"].min().date()
        )

        max_date = (
            expenses_df["Date"].max().date()
        )

        selected_dates = st.date_input(
            "Select Date Range",
            value=(min_date, max_date),
            min_value=min_date,
            max_value=max_date
        )


    # ==================================================
    # APPLY FILTERS
    # ==================================================

    filtered_df = expenses_df.copy()

    if selected_category != "All":

        filtered_df = filtered_df[
            filtered_df["Category"]
            == selected_category
        ]

    if isinstance(
        selected_dates,
        (tuple, list)
    ):

        if len(selected_dates) == 2:

            start_date, end_date = (
                selected_dates
            )

            filtered_df = filtered_df[
                (
                    filtered_df["Date"].dt.date
                    >= start_date
                )
                &
                (
                    filtered_df["Date"].dt.date
                    <= end_date
                )
            ]

    elif selected_dates:

        filtered_df = filtered_df[
            filtered_df["Date"].dt.date
            == selected_dates
        ]


    # ==================================================
    # DASHBOARD METRICS
    # ==================================================

    if not filtered_df.empty:

        total_expense = (
            filtered_df["Amount"].sum()
        )

        transaction_count = len(
            filtered_df
        )

        average_expense = (
            filtered_df["Amount"].mean()
        )

        category_totals = (
            filtered_df.groupby(
                "Category"
            )["Amount"].sum()
        )

        highest_category = (
            category_totals.idxmax()
        )

        metric1, metric2, metric3, metric4 = (
            st.columns(4)
        )

        metric1.metric(
            "Total Expense",
            f"₹{total_expense:.2f}"
        )

        metric2.metric(
            "Transactions",
            transaction_count
        )

        metric3.metric(
            "Average Expense",
            f"₹{average_expense:.2f}"
        )

        metric4.metric(
            "Highest Spending Category",
            highest_category
        )


        # ==================================================
        # EXPENSE TABLE
        # ==================================================

        st.subheader("Expense Records")

        display_df = filtered_df.copy()

        display_df["Date"] = (
            display_df["Date"]
            .dt.strftime("%Y-%m-%d")
        )

        st.dataframe(
            display_df,
            use_container_width=True,
            hide_index=True
        )


        # ==================================================
        # CATEGORY BAR CHART
        # ==================================================

        st.subheader(
            "Expenses by Category"
        )

        category_chart = (
            filtered_df.groupby(
                "Category"
            )["Amount"].sum()
        )

        fig, ax = plt.subplots(
            figsize=(6, 3)
        )

        category_chart.plot(
            kind="barh",
            ax=ax
        )

        ax.set_xlabel(
            "Amount (₹)"
        )

        ax.set_ylabel(
            "Category"
        )

        ax.set_title(
            "Expenses by Category"
        )

        # Start axis from zero
        ax.set_xlim(left=0)

        # Show category names clearly
        ax.tick_params(
            axis="y",
            labelsize=10
        )

        plt.tight_layout()

        st.pyplot(fig)

        plt.close(fig)


        # ==================================================
        # CATEGORY PIE CHART
        # ==================================================

        st.subheader(
            "Category Distribution"
        )

        fig, ax = plt.subplots(
            figsize=(5, 4)
        )

        ax.pie(
            category_chart,
            labels=category_chart.index,
            autopct="%1.1f%%",
            radius=0.6
        )

        ax.set_title(
            "Expense Distribution"
        )

        plt.tight_layout()

        st.pyplot(fig)

        plt.close(fig)


        # ==================================================
        # MONTHLY EXPENSE CHART
        # ==================================================

        st.subheader(
            "Monthly Expenses"
        )

        monthly_df = filtered_df.copy()

        monthly_df["Month"] = (
            monthly_df["Date"]
            .dt.to_period("M")
            .astype(str)
        )

        monthly_totals = (
            monthly_df.groupby(
                "Month"
            )["Amount"].sum()
        )

        st.bar_chart(
            monthly_totals
        )


        # ==================================================
        # CSV DOWNLOAD
        # ==================================================

        st.subheader(
            "Download Expenses"
        )

        download_df = filtered_df.copy()

        download_df["Date"] = (
            pd.to_datetime(
                download_df["Date"],
                errors="coerce"
            )
            .dt.strftime("%Y-%m-%d")
        )

        csv_data = (
            download_df.to_csv(
                index=False
            ).encode("utf-8-sig")
        )

        st.download_button(
            label=(
                "Download Filtered Expenses as CSV"
            ),
            data=csv_data,
            file_name="my_expenses.csv",
            mime="text/csv"
        )


    else:

        st.warning(
            "No expenses match the selected filters."
        )


else:

    st.info(
        "Add your first expense to see the dashboard."
    )
