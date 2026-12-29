import yaml
import json
import os
from typing import Dict, Any, List


def generate_b2b_datasets() -> None:
    """Generates heterogeneous B2B dataset files including OpenAPI YAML, Swagger JSON, Markdown, and Postman collections.

    Creates the target dataset directory if it does not exist and writes out sample specifications for Stripe, SendGrid, Slack, and Twilio.

    Returns:
        None

    Edge Cases:
        - Overwrites existing files in the dataset directory if they already exist.
        - Assumes write permissions are available in the current working directory.
    """
    dataset_dir: str = "dataset"
    os.makedirs(dataset_dir, exist_ok=True)

    # 1. STRIPE - Massive OpenAPI 3.0 YAML (Multiple Endpoints)
    stripe_openapi: Dict[str, Any] = {
        "openapi": "3.0.3",
        "info": {
            "title": "Stripe Full API",
            "version": "v1",
            "description": "Comprehensive B2B Payment processing API."
        },
        "servers": [{"url": "https://api.stripe.com/v1"}],
        "paths": {
            "/customers": {
                "post": {
                    "summary": "Create a customer",
                    "description": "Creates a new customer object.",
                    "requestBody": {
                        "content": {
                            "application/x-www-form-urlencoded": {
                                "schema": {
                                    "type": "object",
                                    "properties": {
                                        "email": {"type": "string"},
                                        "name": {"type": "string"}
                                    }
                                }
                            }
                        }
                    }
                },
                "get": {
                    "summary": "List all customers",
                    "parameters": [
                        {"name": "limit", "in": "query", "schema": {"type": "integer"}}
                    ]
                }
            },
            "/payment_intents": {
                "post": {
                    "summary": "Create a PaymentIntent",
                    "requestBody": {
                        "content": {
                            "application/x-www-form-urlencoded": {
                                "schema": {
                                    "type": "object",
                                    "properties": {
                                        "amount": {"type": "integer"},
                                        "currency": {"type": "string"},
                                        "customer": {"type": "string"}
                                    }
                                }
                            }
                        }
                    }
                }
            },
            "/subscriptions": {
                "post": {
                    "summary": "Create a Subscription",
                    "description": "Subscribes a customer to a specific price plan.",
                    "requestBody": {
                        "content": {
                            "application/x-www-form-urlencoded": {
                                "schema": {
                                    "type": "object",
                                    "properties": {
                                        "customer": {"type": "string"},
                                        "items[0][price]": {"type": "string"}
                                    }
                                }
                            }
                        }
                    }
                }
            },
            "/invoices": {
                "get": {
                    "summary": "List all invoices",
                    "parameters": [
                        {"name": "customer", "in": "query", "schema": {"type": "string"}}
                    ]
                }
            }
        }
    }

    # 2. SENDGRID - Legacy Swagger 2.0 JSON (Different Structure)
    sendgrid_swagger2: Dict[str, Any] = {
        "swagger": "2.0",
        "info": {
            "title": "SendGrid V3 API (Swagger 2.0)",
            "version": "3.0.0"
        },
        "host": "api.sendgrid.com",
        "basePath": "/v3",
        "paths": {
            "/mail/send": {
                "post": {
                    "summary": "Send an email",
                    "parameters": [
                        {
                            "in": "body",
                            "name": "body",
                            "required": True,
                            "schema": {
                                "$ref": "#/definitions/MailSendRequest"
                            }
                        }
                    ]
                }
            },
            "/templates": {
                "get": {
                    "summary": "Retrieve all transactional templates",
                    "responses": {
                        "200": {"description": "List of templates"}
                    }
                }
            }
        },
        "definitions": {
            "MailSendRequest": {
                "type": "object",
                "properties": {
                    "personalizations": {"type": "array"},
                    "from": {"type": "object", "properties": {"email": {"type": "string"}}},
                    "subject": {"type": "string"}
                }
            }
        }
    }

    # 3. SLACK - Unstructured Markdown Documentation (Developer Portal Style)
    slack_markdown: str = "# Slack API Developer Guide\n\nWelcome to the Slack API! Unlike traditional REST specs, here is how you use our API.\n\n## Authentication\nAll requests must include a Bearer token in the header: `Authorization: Bearer xoxb-your-token`.\n\n## POST /api/chat.postMessage\nSends a message to a channel.\n**Content-Type:** application/json\n\n**Payload:**\n- `channel` (string, required): The ID of the channel.\n- `text` (string, required): The message content.\n- `blocks` (array, optional): UI blocks for rich formatting.\n\n## GET /api/users.list\nReturns a list of all users in the workspace.\n**Query Parameters:**\n- `limit` (integer): Number of users to return.\n- `cursor` (string): Pagination cursor.\n"

    # 4. TWILIO - Postman Collection Format (Deeply Nested Array Structure)
    twilio_postman: Dict[str, Any] = {
        "info": {
            "name": "Twilio Communication API",
            "schema": "https://schema.getpostman.com/json/collection/v2.1.0/collection.json"
        },
        "item": [
            {
                "name": "Send SMS",
                "request": {
                    "method": "POST",
                    "header": [{"key": "Authorization", "value": "Basic {{auth}}"}],
                    "url": {
                        "raw": "https://api.twilio.com/2010-04-01/Accounts/:AccountSid/Messages.json",
                        "host": ["https://api.twilio.com"],
                        "path": ["2010-04-01", "Accounts", ":AccountSid", "Messages.json"]
                    },
                    "body": {
                        "mode": "urlencoded",
                        "urlencoded": [
                            {"key": "To", "value": "+1234567890"},
                            {"key": "From", "value": "+0987654321"},
                            {"key": "Body", "value": "Hello World"}
                        ]
                    }
                }
            },
            {
                "name": "Fetch Call Logs",
                "request": {
                    "method": "GET",
                    "url": {
                        "raw": "https://api.twilio.com/2010-04-01/Accounts/:AccountSid/Calls.json",
                        "host": ["https://api.twilio.com"],
                        "path": ["2010-04-01", "Accounts", ":AccountSid", "Calls.json"]
                    }
                }
            }
        ]
    }

    # Write files safely ensuring standard path joins and safety checks
    stripe_file_path = os.path.join(dataset_dir, "stripe_full_openapi.yaml")
    with open(stripe_file_path, 'w') as f:
        yaml.safe_dump(stripe_openapi, f, sort_keys=False)

    sendgrid_file_path = os.path.join(dataset_dir, "sendgrid_swagger_2.json")
    with open(sendgrid_file_path, 'w') as f:
        json.dump(sendgrid_swagger2, f, indent=4)

    slack_file_path = os.path.join(dataset_dir, "slack_dev_guide.md")
    with open(slack_file_path, 'w') as f:
        f.write(slack_markdown)

    twilio_file_path = os.path.join(dataset_dir, "twilio_postman_collection.json")
    with open(twilio_file_path, 'w') as f:
        json.dump(twilio_postman, f, indent=4)

    print("Heterogeneous B2B Database generation complete.")


if __name__ == "__main____":
    pass

if __name__ == "__main__":
    generate_b2b_datasets()
