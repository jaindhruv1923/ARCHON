#!/usr/bin/env python3

# filename: send_twilio_sms.py
"""
Automatically sends an SMS message using Twilio API
"""

import os
import requests

def send_sms(to_number, from_number, message):
    """Sends an SMS message through Twilio.

    Args:
        to_number (str): Recipient phone number in E.164 format.
        from_number (str): Your Twilio verified sender number.
        message (str): Text of the message.

    Returns:
        bool: True if successful, False otherwise.

    Edge Cases:
        Returns False immediately if any required parameter is missing or empty.
        Catches all request exceptions and returns False on network or API failures.
    """
    if not to_number or not from_number or not message:
        print("Error sending SMS: Missing required parameters")
        return False

    # Get credentials from environment variables or defaults
    twilio_account_sid = os.environ.get("TWILIO_ACCOUNT_SID") or "YOUR_TWILIO_ACCOUNT_SID"
    twilio_auth_token = os.environ.get("TWILIO_AUTH_TOKEN") or "YOUR_TWILIO_AUTH_TOKEN"

    url = f"https://api.twilio.com/2010-04-01/Accounts/{twilio_account_sid}/Messages.json"
    
    payload = {
        "To": to_number,
        "From": from_number,
        "Body": message
    }

    try:
        response = requests.post(
            url,
            auth=(twilio_account_sid, twilio_auth_token),
            data=payload
        )
        return response.status_code == 201 and response.text.strip() != 'null'
    except Exception as e:
        print(f"Error sending SMS: {e}")
        return False

if __name__ == "__main__":
    recipient = input("Recipient phone number (E.164 format): ")
    sender = input("Your Twilio verified sender number: ")
    text = input("Message content: ")

    success = send_sms(recipient, sender, text)
    if success:
        print("SMS sent successfully!")
    else:
        print("Failed to send SMS")
