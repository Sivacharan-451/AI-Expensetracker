AI Expense Categorizer
A Python-based expense tracking application that uses machine learning
to automatically categorize expenses and provides a dashboard to review
and analyze spending.
Features
- Predicts an expense category from its description using a machine
  learning model
- Displays the model's prediction confidence
- Saves expense records in a SQLite database
- Add, edit, and delete expenses
- Filter expenses by category and date range
- Dashboard metrics, including total expenses, transaction count,
  average expense, and highest-spending category
- Visualizations for category distribution and monthly spending
- Download filtered expense records as a CSV file
Technologies Used
- Python
- Streamlit
- Pandas
- Scikit-learn
- SQLite
- Matplotlib
Expense Categories
The model is trained to classify expenses into these categories:
- Food
- Travel

AI-Expensetracker/
├── .venv/              # Python virtual environment
├── app.py              # Streamlit application and ML prediction
├── expenses.csv        # Training data for the categorization model
├── test_model.py       # Model evaluation script
├── database.py         # SQLite database operations
├── expenses.db         # Local expense database (created by the app)
└── .gitignore          # Files excluded from Git
- Shopping
- Bills
- Entertainment
