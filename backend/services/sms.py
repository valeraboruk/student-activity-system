from twilio.rest import Client

ACCOUNT_SID = "USbb2362bc0fbd433b8d063975da32bd0c"
AUTH_TOKEN = "YOUR_TOKEN"

FROM_PHONE = "+375298334376"
TO_PHONE = "+375333049437"

client = Client(ACCOUNT_SID, AUTH_TOKEN)

def send_alert():

    client.messages.create(
        body="⚠️ Подозрение на списывание ученика!",
        from_=FROM_PHONE,
        to=TO_PHONE
    )