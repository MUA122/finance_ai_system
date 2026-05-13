# AI Finance Manager - Streamlit Project

## Demo Login
Username: mahmoud  
Password: 12345

## How to Run
1. Install Python 3.10+
2. Open terminal in this folder
3. Run:

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Files
- `app.py`: Main Streamlit app
- `sample_transactions.csv`: Sample CSV file to upload
- `requirements.txt`: Required Python libraries

## Email Notification
To enable email notification:
1. Enable 2-Step Verification in Gmail.
2. Create a Gmail App Password.
3. Open `app.py`.
4. Edit these values:

```python
EMAIL_NOTIFICATIONS_ENABLED = True
SENDER_EMAIL = "your_sender_email@gmail.com"
SENDER_APP_PASSWORD = "your_gmail_app_password"
RECEIVER_EMAIL = "your_receiver_email@gmail.com"
```

## How to Trigger Anomaly Alert
With the sample CSV data, add a new Expense transaction with amount:
- 10,000 EGP or more

The app will show:
- Unusual transaction detected
- Email notification if enabled
