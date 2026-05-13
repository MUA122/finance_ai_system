import streamlit as st
import pandas as pd
import numpy as np
import os
import smtplib
from email.message import EmailMessage
from datetime import datetime
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import LabelEncoder
import plotly.express as px
import plotly.graph_objects as go

# =====================================================
# AI-Powered Personal Finance Management Platform
# Mahmoud Usama - Data Science & Algorithms Project
# =====================================================

st.set_page_config(
    page_title="AI Finance Manager",
    page_icon="💰",
    layout="wide"
)

# ---------------- CONFIG ----------------
DATA_FILE = "transactions.csv"

# Demo login credentials
DEMO_USERNAME = "mahmoud"
DEMO_PASSWORD = "12345"

# Email notification settings
# IMPORTANT:
# 1) Use Gmail App Password, not your normal Gmail password.
# 2) Enable 2-Step Verification in Gmail first.
# 3) Replace the values below with your real sender and receiver email.
EMAIL_NOTIFICATIONS_ENABLED = True
SENDER_EMAIL = "mahmoudusama44@gmail.com"
SENDER_APP_PASSWORD = "sxiltjpnnprjrooh"
RECEIVER_EMAIL = "mariam.sut115@gmail.com"

# Z-score threshold. Any expense with z-score >= this value is unusual.
ANOMALY_ZSCORE_THRESHOLD = 2.0

DEFAULT_CATEGORIES = [
    "Food", "Transportation", "Rent", "Bills", "Entertainment",
    "Shopping", "Health", "Education", "Salary", "Freelance", "Other"
]

BUDGET_LIMITS = {
    "Food": 3000,
    "Transportation": 1200,
    "Rent": 5000,
    "Bills": 1500,
    "Entertainment": 1500,
    "Shopping": 2500,
    "Health": 1500,
    "Education": 2000,
    "Other": 1500
}


# ---------------- STYLE ----------------
st.markdown("""
<style>
    .main-title {
        font-size: 42px;
        font-weight: 800;
        color: #111827;
        margin-bottom: 0;
    }
    .sub-title {
        font-size: 17px;
        color: #6B7280;
        margin-top: 4px;
        margin-bottom: 25px;
    }
    .metric-card {
        background: #ffffff;
        padding: 18px;
        border-radius: 18px;
        border: 1px solid #e5e7eb;
        box-shadow: 0 8px 25px rgba(0,0,0,0.05);
    }
    .success-box {
        background: #ECFDF5;
        border: 1px solid #10B981;
        color: #065F46;
        padding: 14px 18px;
        border-radius: 14px;
        font-weight: 600;
    }
    .warning-box {
        background: #FEF2F2;
        border: 1px solid #EF4444;
        color: #991B1B;
        padding: 14px 18px;
        border-radius: 14px;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)


# ---------------- DATA FUNCTIONS ----------------
def load_data():
    if os.path.exists(DATA_FILE):
        data = pd.read_csv(DATA_FILE)
    else:
        data = pd.DataFrame(columns=["date", "type", "amount", "category", "description", "balance"])
        data.to_csv(DATA_FILE, index=False)

    if not data.empty:
        data["date"] = pd.to_datetime(data["date"], errors="coerce")
        data["amount"] = pd.to_numeric(data["amount"], errors="coerce").fillna(0)
        data["balance"] = pd.to_numeric(data["balance"], errors="coerce").fillna(0)
        data["type"] = data["type"].fillna("Expense")
        data["category"] = data["category"].fillna("Other")
        data["description"] = data["description"].fillna("")
        data = data.drop_duplicates()
        data = data.sort_values("date")
    return data


def save_data(data):
    data = data.copy()
    data["date"] = pd.to_datetime(data["date"], errors="coerce").dt.strftime("%Y-%m-%d")
    data.to_csv(DATA_FILE, index=False)


def calculate_running_balance(data):
    if data.empty:
        return data
    data = data.sort_values("date").copy()
    signed_amount = np.where(data["type"].str.lower() == "income", data["amount"], -data["amount"])
    data["balance"] = signed_amount.cumsum()
    return data


def auto_categorize(description):
    text = str(description).lower()

    rules = {
        "Food": ["food", "restaurant", "meal", "lunch", "dinner", "breakfast", "groceries", "supermarket"],
        "Transportation": ["uber", "taxi", "bus", "metro", "fuel", "gas", "transport"],
        "Rent": ["rent", "room", "apartment"],
        "Bills": ["bill", "internet", "mobile", "electricity", "water", "gas bill"],
        "Entertainment": ["cinema", "movie", "game", "trip", "netflix"],
        "Shopping": ["clothes", "shoes", "shopping", "shirt", "store"],
        "Health": ["medicine", "doctor", "pharmacy", "clinic"],
        "Education": ["course", "book", "university", "tuition"],
        "Salary": ["salary", "payroll"],
        "Freelance": ["freelance", "client", "task", "project payment"]
    }

    for category, keywords in rules.items():
        if any(word in text for word in keywords):
            return category

    return "Other"


# ---------------- ML / ANALYTICS FUNCTIONS ----------------
def detect_anomalies_zscore(data):
    expenses = data[data["type"].str.lower() == "expense"].copy()

    if len(expenses) < 3:
        data["z_score"] = 0
        data["is_anomaly"] = False
        return data

    mean_amount = expenses["amount"].mean()
    std_amount = expenses["amount"].std()

    if std_amount == 0 or np.isnan(std_amount):
        data["z_score"] = 0
        data["is_anomaly"] = False
        return data

    data["z_score"] = 0.0
    expense_index = data["type"].str.lower() == "expense"
    data.loc[expense_index, "z_score"] = (data.loc[expense_index, "amount"] - mean_amount) / std_amount
    data["is_anomaly"] = data["z_score"] >= ANOMALY_ZSCORE_THRESHOLD
    return data


def classify_financial_risk(data):
    if data.empty:
        return "No Data", 0

    income = data[data["type"].str.lower() == "income"]["amount"].sum()
    expenses = data[data["type"].str.lower() == "expense"]["amount"].sum()

    if income <= 0:
        return "High Risk", 20

    expense_ratio = expenses / income

    if expense_ratio < 0.6:
        return "Stable", 90
    elif expense_ratio < 0.85:
        return "Caution", 65
    else:
        return "High Risk", 35


def forecast_next_month_expenses(data):
    expenses = data[data["type"].str.lower() == "expense"].copy()

    if expenses.empty or len(expenses) < 4:
        return None, None

    expenses["date"] = pd.to_datetime(expenses["date"])
    monthly = expenses.groupby(expenses["date"].dt.to_period("M"))["amount"].sum().reset_index()
    monthly["date"] = monthly["date"].astype(str)

    if len(monthly) < 2:
        current_total = monthly["amount"].iloc[0]
        return float(current_total), "Not enough monthly data. Using current month as an estimate."

    monthly["month_index"] = range(1, len(monthly) + 1)

    model = LinearRegression()
    X = monthly[["month_index"]]
    y = monthly["amount"]
    model.fit(X, y)

    next_index = [[len(monthly) + 1]]
    prediction = model.predict(next_index)[0]

    return max(float(prediction), 0), None


def generate_smart_advice(data):
    advice = []

    if data.empty:
        return ["Add transactions first to generate financial advice."]

    income = data[data["type"].str.lower() == "income"]["amount"].sum()
    expenses = data[data["type"].str.lower() == "expense"]["amount"].sum()

    if income > 0:
        ratio = expenses / income
        if ratio > 0.85:
            advice.append("Your expenses are very close to your income. Try to reduce non-essential spending.")
        elif ratio > 0.6:
            advice.append("Your spending level is moderate. Consider setting category budgets to improve savings.")
        else:
            advice.append("Your financial behavior looks stable. You are spending less than 60% of your income.")

    category_expenses = data[data["type"].str.lower() == "expense"].groupby("category")["amount"].sum()
    if not category_expenses.empty:
        top_category = category_expenses.idxmax()
        top_amount = category_expenses.max()
        advice.append(f"Your highest spending category is {top_category} with total expenses of {top_amount:,.0f} EGP.")

        if top_category in BUDGET_LIMITS and top_amount > BUDGET_LIMITS[top_category]:
            advice.append(f"You exceeded the suggested {top_category} budget by {top_amount - BUDGET_LIMITS[top_category]:,.0f} EGP.")

    return advice


def send_email_notification(transaction):
    if not EMAIL_NOTIFICATIONS_ENABLED:
        return False, "Email notifications are disabled. Set EMAIL_NOTIFICATIONS_ENABLED = True after adding Gmail settings."

    try:
        msg = EmailMessage()
        msg["Subject"] = "Unusual Transaction Detected - AI Finance Manager"
        msg["From"] = SENDER_EMAIL
        msg["To"] = RECEIVER_EMAIL

        msg.set_content(
            f"""Unusual transaction detected!

Amount: {transaction['amount']} EGP
Type: {transaction['type']}
Category: {transaction['category']}
Date: {transaction['date']}
Description: {transaction['description']}

This alert was generated using Z-Score anomaly detection.
"""
        )

        with smtplib.SMTP_SSL("smtp.gmail.com", 465) as smtp:
            smtp.login(SENDER_EMAIL, SENDER_APP_PASSWORD)
            smtp.send_message(msg)

        return True, "Email notification sent successfully."

    except Exception as e:
        return False, f"Email notification failed: {e}"


# ---------------- LOGIN ----------------
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

if not st.session_state.logged_in:
    st.markdown("<h1 class='main-title'>AI Finance Manager</h1>", unsafe_allow_html=True)
    st.markdown("<p class='sub-title'>Login to access your personal finance dashboard.</p>", unsafe_allow_html=True)

    with st.container():
        username = st.text_input("Username", placeholder="Enter username")
        password = st.text_input("Password", type="password", placeholder="Enter password")

        if st.button("Login", use_container_width=True):
            if username == DEMO_USERNAME and password == DEMO_PASSWORD:
                st.session_state.logged_in = True
                st.rerun()
            else:
                st.error("Invalid username or password.")

    st.info("Demo login: username = mahmoud / password = 12345")
    st.stop()


# ---------------- MAIN APP ----------------
st.sidebar.title("AI Finance Manager")
page = st.sidebar.radio(
    "Navigation",
    ["Dashboard", "Add Transaction", "Upload CSV", "AI Insights", "Export Data", "Settings"]
)

if st.sidebar.button("Logout"):
    st.session_state.logged_in = False
    st.rerun()

data = load_data()
data = calculate_running_balance(data)
data = detect_anomalies_zscore(data)
save_data(data)


# ---------------- DASHBOARD ----------------
if page == "Dashboard":
    st.markdown("<h1 class='main-title'>Financial Dashboard</h1>", unsafe_allow_html=True)
    st.markdown("<p class='sub-title'>Track income, expenses, balance, and spending patterns.</p>", unsafe_allow_html=True)

    if data.empty:
        st.warning("No transactions found. Add transactions or upload a CSV file first.")
    else:
        total_income = data[data["type"].str.lower() == "income"]["amount"].sum()
        total_expenses = data[data["type"].str.lower() == "expense"]["amount"].sum()
        balance = total_income - total_expenses
        risk_level, health_score = classify_financial_risk(data)

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Income", f"{total_income:,.0f} EGP")
        col2.metric("Total Expenses", f"{total_expenses:,.0f} EGP")
        col3.metric("Current Balance", f"{balance:,.0f} EGP")
        col4.metric("Health Score", f"{health_score}/100", risk_level)

        st.divider()

        expense_data = data[data["type"].str.lower() == "expense"]

        c1, c2 = st.columns(2)

        with c1:
            if not expense_data.empty:
                category_chart = expense_data.groupby("category")["amount"].sum().reset_index()
                fig = px.pie(category_chart, names="category", values="amount", title="Expenses by Category")
                st.plotly_chart(fig, use_container_width=True)

        with c2:
            trend = data.groupby(["date", "type"])["amount"].sum().reset_index()
            fig = px.line(trend, x="date", y="amount", color="type", markers=True, title="Income vs Expense Over Time")
            st.plotly_chart(fig, use_container_width=True)

        balance_fig = px.line(data, x="date", y="balance", markers=True, title="Balance Progression")
        st.plotly_chart(balance_fig, use_container_width=True)

        st.subheader("Recent Transactions")
        st.dataframe(data.sort_values("date", ascending=False), use_container_width=True)


# ---------------- ADD TRANSACTION ----------------
elif page == "Add Transaction":
    st.markdown("<h1 class='main-title'>Add New Transaction</h1>", unsafe_allow_html=True)
    st.markdown("<p class='sub-title'>Add income or expense records manually.</p>", unsafe_allow_html=True)

    with st.form("add_transaction_form"):
        col1, col2 = st.columns(2)

        with col1:
            transaction_date = st.date_input("Transaction Date", datetime.today())
            transaction_type = st.selectbox("Transaction Type", ["Expense", "Income"])
            amount = st.number_input("Amount", min_value=1.0, step=50.0)

        with col2:
            description = st.text_input("Description", placeholder="Example: Restaurant, Uber, Salary...")
            auto_category = auto_categorize(description)
            category = st.selectbox(
                "Category",
                DEFAULT_CATEGORIES,
                index=DEFAULT_CATEGORIES.index(auto_category) if auto_category in DEFAULT_CATEGORIES else DEFAULT_CATEGORIES.index("Other")
            )

        submitted = st.form_submit_button("Add Transaction", use_container_width=True)

    if submitted:
        new_row = pd.DataFrame([{
            "date": pd.to_datetime(transaction_date),
            "type": transaction_type,
            "amount": amount,
            "category": category,
            "description": description,
            "balance": 0
        }])

        updated_data = pd.concat([data.drop(columns=["z_score", "is_anomaly"], errors="ignore"), new_row], ignore_index=True)
        updated_data = calculate_running_balance(updated_data)
        updated_data = detect_anomalies_zscore(updated_data)
        save_data(updated_data)

        inserted_transaction = updated_data.iloc[-1]

        if bool(inserted_transaction["is_anomaly"]):
            st.markdown(
                f"<div class='warning-box'>Unusual transaction detected! Z-Score: {inserted_transaction['z_score']:.2f}</div>",
                unsafe_allow_html=True
            )

            sent, message = send_email_notification(inserted_transaction)
            if sent:
                st.success(message)
            else:
                st.warning(message)
        else:
            st.markdown("<div class='success-box'>Transaction added successfully.</div>", unsafe_allow_html=True)

        st.info("The transaction has been saved into transactions.csv.")


# ---------------- UPLOAD CSV ----------------
elif page == "Upload CSV":
    st.markdown("<h1 class='main-title'>Upload CSV Transactions</h1>", unsafe_allow_html=True)
    st.markdown("<p class='sub-title'>Upload transactions exported from a bank, InstaPay, or another finance app.</p>", unsafe_allow_html=True)

    st.write("Required columns:")
    st.code("date,type,amount,category,description,balance")

    uploaded_file = st.file_uploader("Choose CSV file", type=["csv"])

    if uploaded_file is not None:
        try:
            uploaded_df = pd.read_csv(uploaded_file)

            required_columns = ["date", "type", "amount", "category", "description", "balance"]
            missing = [col for col in required_columns if col not in uploaded_df.columns]

            if missing:
                st.error(f"Missing columns: {missing}")
            else:
                uploaded_df["date"] = pd.to_datetime(uploaded_df["date"], errors="coerce")
                uploaded_df["amount"] = pd.to_numeric(uploaded_df["amount"], errors="coerce").fillna(0)
                uploaded_df["description"] = uploaded_df["description"].fillna("")
                uploaded_df["category"] = uploaded_df["category"].fillna("Other")

                # Auto categorize rows with empty category
                uploaded_df.loc[uploaded_df["category"].eq(""), "category"] = uploaded_df["description"].apply(auto_categorize)

                merged = pd.concat(
                    [data.drop(columns=["z_score", "is_anomaly"], errors="ignore"), uploaded_df],
                    ignore_index=True
                )
                merged = calculate_running_balance(merged)
                merged = detect_anomalies_zscore(merged)
                save_data(merged)

                anomalies = merged[merged["is_anomaly"] == True]

                st.success("CSV uploaded and merged successfully.")
                st.dataframe(uploaded_df, use_container_width=True)

                if not anomalies.empty:
                    st.warning(f"{len(anomalies)} unusual transaction(s) detected after upload.")

        except Exception as e:
            st.error(f"Failed to read CSV file: {e}")


# ---------------- AI INSIGHTS ----------------
elif page == "AI Insights":
    st.markdown("<h1 class='main-title'>AI Insights</h1>", unsafe_allow_html=True)
    st.markdown("<p class='sub-title'>Analyze risk level, anomalies, forecast, and financial advice.</p>", unsafe_allow_html=True)

    if data.empty:
        st.warning("No data available.")
    else:
        risk_level, health_score = classify_financial_risk(data)
        prediction, note = forecast_next_month_expenses(data)

        col1, col2 = st.columns(2)
        col1.metric("Financial Risk Level", risk_level)
        col2.metric("Financial Health Score", f"{health_score}/100")

        st.divider()

        st.subheader("Unusual Transaction Detection - Z-Score")
        anomalies = data[data["is_anomaly"] == True]

        if anomalies.empty:
            st.success("No unusual transactions detected.")
        else:
            st.error(f"{len(anomalies)} unusual transaction(s) detected.")
            st.dataframe(anomalies[["date", "type", "amount", "category", "description", "z_score"]], use_container_width=True)

        st.divider()

        st.subheader("Next Month Expense Forecast")
        if prediction is None:
            st.warning("Not enough data to forecast next month expenses.")
        else:
            st.metric("Predicted Expenses Next Month", f"{prediction:,.0f} EGP")
            if note:
                st.info(note)

        st.divider()

        st.subheader("Smart Financial Advice")
        for item in generate_smart_advice(data):
            st.write(f"• {item}")


# ---------------- EXPORT DATA ----------------
elif page == "Export Data":
    st.markdown("<h1 class='main-title'>Export Data</h1>", unsafe_allow_html=True)
    st.markdown("<p class='sub-title'>Download your transactions as a CSV file.</p>", unsafe_allow_html=True)

    csv = data.drop(columns=["z_score", "is_anomaly"], errors="ignore").to_csv(index=False).encode("utf-8")

    st.download_button(
        label="Download CSV",
        data=csv,
        file_name="transactions_export.csv",
        mime="text/csv",
        use_container_width=True
    )

    st.dataframe(data, use_container_width=True)


# ---------------- SETTINGS ----------------
elif page == "Settings":
    st.markdown("<h1 class='main-title'>Settings & Testing</h1>", unsafe_allow_html=True)
    st.markdown("<p class='sub-title'>Useful information for testing the project.</p>", unsafe_allow_html=True)

    st.subheader("Login Credentials")
    st.code(f"Username: {DEMO_USERNAME}\nPassword: {DEMO_PASSWORD}")

    st.subheader("Email Notification Setup")
    st.write("To enable email alerts:")
    st.code("""
EMAIL_NOTIFICATIONS_ENABLED = True
SENDER_EMAIL = "mahmoudusama44@gmail.com"
SENDER_APP_PASSWORD = "sxiltjpnnprjrooh"
RECEIVER_EMAIL = "mariam.sut115@gmail.com"
""")

    st.warning("Use Gmail App Password, not your normal Gmail password.")

    st.subheader("How to Trigger an Email Alert")
    st.write(
        f"Add an Expense transaction with a large amount. With the sample data, try adding an expense of 10,000 EGP or more. "
        f"The system uses Z-Score threshold = {ANOMALY_ZSCORE_THRESHOLD}."
    )

    st.subheader("CSV Format")
    st.code("date,type,amount,category,description,balance")
