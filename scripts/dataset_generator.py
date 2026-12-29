import os

os.makedirs("dataset", exist_ok=True)

payments_yaml = """
openapi: 3.0.3
info:
  title: Enterprise Payments API
  version: 2.1.0
paths:
  /v2/payments/charge:
    post:
      summary: Create a card charge
      description: Requires Idempotency-Key header and Bearer Auth token.
      parameters:
        - in: header
          name: Idempotency-Key
          required: true
          schema:
            type: string
      requestBody:
        required: true
        content:
          application/json:
            schema:
              type: object
              required: [amount, currency, customer_id]
              properties:
                amount:
                  type: integer
                  description: Amount in cents (e.e. 1000 = $10.00)
                currency:
                  type: string
                  example: usd
                customer_id:
                  type: string
                  example: cus_89210
  /v2/payments/refund:
    post:
      summary: Issue a payment refund
      parameters:
        - in: header
          name: Idempotency-Key
          required: true
          schema:
            type: string
      requestBody:
        required: true
        content:
          application/json:
            schema:
              type: object
              required: [charge_id, amount]
              properties:
                charge_id:
                  type: string
                amount:
                  type: integer
                reason:
                  type: string
                  enum: [duplicate, fraudulent, requested_by_customer]
"""

def generate_dataset() -> None:
    """Generates sample OpenAPI dataset files for the enterprise payments API.

    Creates the output directory if it does not exist and writes the payments
    YAML specification file to disk.

    Returns:
        None

    Raises:
        IOError: If writing to the dataset directory fails.
    """
    try:
        os.makedirs("dataset", exist_ok=True)
        with open("dataset/payments_v2.yaml", "w") as f:
            f.write(payments_yaml.strip())
        print("Dataset generated successfully in ./dataset/")
    except OSError as e:
        print(f"Error generating dataset: {e}")
        raise

if __name__ == "__main__":
    generate_dataset()
