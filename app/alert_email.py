"""Send a manually selected alert to the configured team mailbox."""

from email.message import EmailMessage
import os
import smtplib
import ssl


def send_alert_email(transaction_id, source, reason):
    message = EmailMessage()
    message["From"] = os.environ["FRAUD_SMTP_FROM"]
    message["To"] = os.environ["FRAUD_SMTP_TO"]
    message["Subject"] = f"Cảnh báo giao dịch #{transaction_id}"
    message.set_content(f"Giao dịch #{transaction_id}\nNguồn: {source}\nLý do cảnh báo: {reason}\n"
                        "Mở mục Duyệt cảnh báo và tra cứu theo mã giao dịch.")
    with smtplib.SMTP(os.environ["FRAUD_SMTP_HOST"], int(os.getenv("FRAUD_SMTP_PORT", "587")), timeout=8) as smtp:
        smtp.starttls(context=ssl.create_default_context())
        if username := os.getenv("FRAUD_SMTP_USER"):
            smtp.login(username, os.environ["FRAUD_SMTP_PASSWORD"])
        smtp.send_message(message)
