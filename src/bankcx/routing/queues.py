"""Map the 77 Banking77 intents to 7 service queues.

The dataset only has intents. The queue grouping is our own illustrative design for the
case study (a bank would replace it with its real team structure); it is not part of Banking77.
"""

from __future__ import annotations

QUEUES: dict[str, list[str]] = {
    "cards": [
        "activate_my_card", "apple_pay_or_google_pay", "atm_support", "card_about_to_expire",
        "card_acceptance", "card_arrival", "card_delivery_estimate", "card_linking", "card_not_working",
        "card_swallowed", "change_pin", "contactless_not_working", "disposable_card_limits",
        "get_disposable_virtual_card", "get_physical_card", "getting_spare_card", "getting_virtual_card",
        "order_physical_card", "pin_blocked", "virtual_card_not_working", "visa_or_mastercard",
    ],
    "fraud_and_security": [
        "card_payment_not_recognised", "cash_withdrawal_not_recognised", "compromised_card",
        "direct_debit_payment_not_recognised", "lost_or_stolen_card", "lost_or_stolen_phone",
    ],
    "payments_and_disputes": [
        "Refund_not_showing_up", "card_payment_fee_charged", "card_payment_wrong_exchange_rate",
        "cash_withdrawal_charge", "declined_card_payment", "declined_cash_withdrawal",
        "extra_charge_on_statement", "pending_card_payment", "pending_cash_withdrawal", "request_refund",
        "reverted_card_payment?", "transaction_charged_twice", "wrong_amount_of_cash_received",
        "wrong_exchange_rate_for_cash_withdrawal",
    ],
    "transfers": [
        "balance_not_updated_after_bank_transfer", "beneficiary_not_allowed", "cancel_transfer",
        "declined_transfer", "failed_transfer", "pending_transfer", "receiving_money",
        "transfer_fee_charged", "transfer_into_account", "transfer_not_received_by_recipient",
        "transfer_timing",
    ],
    "top_ups": [
        "automatic_top_up", "balance_not_updated_after_cheque_or_cash_deposit", "pending_top_up",
        "top_up_by_bank_transfer_charge", "top_up_by_card_charge", "top_up_by_cash_or_cheque",
        "top_up_failed", "top_up_limits", "top_up_reverted", "topping_up_by_card", "verify_top_up",
    ],
    "fx_and_currencies": [
        "country_support", "exchange_charge", "exchange_rate", "exchange_via_app",
        "fiat_currency_support", "supported_cards_and_currencies",
    ],
    "account_and_identity": [
        "age_limit", "edit_personal_details", "passcode_forgotten", "terminate_account",
        "unable_to_verify_identity", "verify_my_identity", "verify_source_of_funds", "why_verify_identity",
    ],
}

INTENT_TO_QUEUE: dict[str, str] = {i: q for q, intents in QUEUES.items() for i in intents}
HUMAN_QUEUE = "human_triage"


def queue_for(intent: str) -> str:
    return INTENT_TO_QUEUE.get(intent, HUMAN_QUEUE)
