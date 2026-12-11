"""Generate realistic sample tickets and a 20-ticket hand-labeled evaluation set."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent / "data"

SAMPLE_TICKETS: list[dict[str, str]] = [
    # --- Fast Food (12 tickets) ---
    {
        "id": "10482",
        "subject": "Double charged for subscription & meal pass",
        "body": "Hi, I was charged twice for my March subscription. Please refund one payment today, this is urgent. Order #10482",
    },
    {
        "id": "FF-102",
        "subject": "Missing fries and drinks in delivery",
        "body": "Our family combo arrived 20 minutes ago from BurgerHub via courier, and both large fries plus two milkshakes are missing from the sealed bag. Order #FF-102.",
    },
    {
        "id": "FF-103",
        "subject": "Cold food and spilled soup",
        "body": "The spicy chicken ramen spilled inside the paper bag and everything arrived stone cold after sitting at the restaurant for 45 minutes.",
    },
    {
        "id": "FF-104",
        "subject": "App crashes on Apple Pay checkout",
        "body": "Every time I tap Apple Pay on the iOS mobile app v4.2, the screen freezes for 3 seconds and crashes back to my home screen.",
    },
    {
        "id": "FF-105",
        "subject": "Promo code BOGO50 did not apply",
        "body": "I entered the BOGO50 coupon at checkout and saw the discount preview, but my card was charged the full $34.80 anyway.",
    },
    {
        "id": "FF-106",
        "subject": "Severe allergen mix-up in order",
        "body": "URGENT: I explicitly selected nut-free and dairy-free modifications for my child's meal, and you delivered a peanut satay wrap. This is a medical safety issue!",
    },
    {
        "id": "FF-107",
        "subject": "Locked out of rewards account",
        "body": "I changed my phone number last week and now your 2FA SMS code goes to my old number. I cannot log in to use my 2,400 loyalty points.",
    },
    {
        "id": "FF-108",
        "subject": "Driver marked delivered but nothing arrived",
        "body": "The tracking map shows my pizza was delivered 15 minutes ago, but there is nothing at my front porch and the driver is not answering calls.",
    },
    {
        "id": "FF-109",
        "subject": "Thanks for the super fast lunch delivery!",
        "body": "Just wanted to say the new crispy tofu bowl was hot, fresh, and delivered in 18 minutes. Keep up the great work!",
    },
    {
        "id": "FF-110",
        "subject": "Do you offer vegan cheese at Downtown branch?",
        "body": "Hi, I am planning to order group lunch next Friday and wanted to ask if your Downtown branch carries vegan mozzarella and what hours you open.",
    },
    {
        "id": "FF-111",
        "subject": "Checkout button greyed out on Android",
        "body": "After selecting pickup at the Westside drive-thru, the green Place Order button stays disabled even though my card and pickup time are filled in.",
    },
    {
        "id": "FF-112",
        "subject": "Refund still pending after 9 days",
        "body": "My cancelled breakfast order from March 1 was supposed to be refunded within 3-5 business days, but I still do not see the $18.40 credit on my Visa.",
    },
    # --- E-Commerce (12 tickets) ---
    {
        "id": "EC-201",
        "subject": "Package delivered to wrong apartment",
        "body": "My wireless headphones (#EC-201) show delivered with a photo of a lobby I do not recognize. Please help locate or reship my order.",
    },
    {
        "id": "EC-202",
        "subject": "Received shattered ceramic mug",
        "body": "I opened my box today and the ceramic pour-over kettle arrived cracked into pieces because there was zero bubble wrap inside.",
    },
    {
        "id": "EC-203",
        "subject": "Charged three times after payment timeout",
        "body": "Your checkout page timed out twice with Error 504, so I refreshed and paid again. Now my bank statement shows three separate $129.00 charges!",
    },
    {
        "id": "EC-204",
        "subject": "Search filter resets on mobile web",
        "body": "Whenever I filter sneakers by Size 10 and sort by Price Low-to-High on Safari, scrolling to page 2 wipes all filters and shows random items.",
    },
    {
        "id": "EC-205",
        "subject": "Need GST/VAT invoice for corporate order",
        "body": "Could you send a corrected PDF tax invoice for order #EC-205 with our company VAT number included? The portal download is missing our billing address.",
    },
    {
        "id": "EC-206",
        "subject": "Cannot reset password - email link expired immediately",
        "body": "I have requested four password reset links today and every single link says 'Token expired' the second I click it. Please help me regain access.",
    },
    {
        "id": "EC-207",
        "subject": "Tracking stuck on Label Created for 6 days",
        "body": "I paid for 2-day express shipping on Monday and the carrier tracking still says 'Shipping label created, awaiting item'. When will this actually ship?",
    },
    {
        "id": "EC-208",
        "subject": "Wrong shoe size sent in box",
        "body": "The box label says Women's 7.5, which is what I ordered, but the sneakers inside the box are Men's 10. Need an exchange before my trip on Saturday.",
    },
    {
        "id": "EC-209",
        "subject": "Gift card balance wiped to $0 after error",
        "body": "I applied my $75 gift card at checkout, the site threw a 500 Internal Server Error, the order never went through, and now my gift card balance says $0.00.",
    },
    {
        "id": "EC-210",
        "subject": "Suggestion for wishlist folders",
        "body": "Love shopping here! It would be awesome if we could organize saved items into custom wishlist folders like Home Office and Gifts.",
    },
    {
        "id": "EC-211",
        "subject": "Unauthorized login alert from another country",
        "body": "I just got an email that someone logged into my account from Moscow and changed my shipping address! Lock my account immediately!",
    },
    {
        "id": "EC-212",
        "subject": "Product images fail to load in dark mode",
        "body": "When Android dark mode is turned on, product gallery thumbnails on your app turn into blank black squares unless I tap each one.",
    },
    # --- Fintech (11 tickets) ---
    {
        "id": "FN-301",
        "subject": "Unauthorized $1,450 wire transfer in progress",
        "body": "EMERGENCY: I did NOT authorize a $1,450 wire transfer initiated 3 minutes ago and my password was just changed! Freeze my account immediately!",
    },
    {
        "id": "FN-302",
        "subject": "ATM cash did not dispense but account debited",
        "body": "I tried withdrawing $200 at an ATM 30 minutes ago. The machine timed out with no cash dispensed, yet my checking balance dropped by $200.",
    },
    {
        "id": "FN-303",
        "subject": "KYC document upload keeps failing",
        "body": "I am trying to complete identity verification by uploading my driver's license, and after clicking Submit the spinner spins forever without completing.",
    },
    {
        "id": "FN-304",
        "subject": "Card declined overseas despite travel notice",
        "body": "I set a travel notice for Japan last week, yet my debit card is getting declined at every train station and restaurant right now. Urgent!",
    },
    {
        "id": "FN-305",
        "subject": "Duplicate monthly Pro Plan fee",
        "body": "You billed me $19.99 on March 1 and another $19.99 on March 2 for the same Pro Plan wallet tier. Please reverse the extra charge.",
    },
    {
        "id": "FN-306",
        "subject": "Biometric FaceID login crashes app",
        "body": "Since updating to iOS 19.1 yesterday, enabling FaceID causes the banking app to crash immediately on launch before showing the PIN fallback.",
    },
    {
        "id": "FN-307",
        "subject": "Update legal name after marriage",
        "body": "Hi, I need to update my legal surname on my brokerage account and upload my marriage certificate. Where can I submit that securely?",
    },
    {
        "id": "FN-308",
        "subject": "Physical debit card never arrived",
        "body": "It has been 14 business days since I ordered my replacement physical debit card and it still hasn't arrived in the mail.",
    },
    {
        "id": "FN-309",
        "subject": "API webhook returning 502 on payout events",
        "body": "Our merchant integration is receiving 502 Bad Gateway responses when querying /v2/payouts since 08:00 UTC today. Please check if there is a regression.",
    },
    {
        "id": "FN-310",
        "subject": "Question about international SWIFT fees",
        "body": "Hello, before I send an international transfer next month, could you share your standard fee schedule for USD to EUR SWIFT wires?",
    },
    {
        "id": "FN-311",
        "subject": "Foreign transaction fee charged on fee-free card",
        "body": "My Metal tier card advertises 0% foreign transaction fees, yet my London hotel charge includes a 3% FX fee. Please review and credit it back.",
    },
]

LABELED_TEST_SET: list[dict[str, str]] = [
    {
        "id": "TEST-01",
        "subject": "Double charged on March subscription",
        "body": "Hi, I was charged twice for my March subscription. Please refund one payment today, this is urgent. Order #10482",
        "expected_category": "Billing",
        "expected_priority": "P2",
        "expected_team": "Payments team",
    },
    {
        "id": "TEST-02",
        "subject": "Unauthorized transfer & account takeover",
        "body": "URGENT SECURITY ALERT: Someone logged into my fintech wallet from an unknown device, disabled my 2FA, and initiated a $2,300 withdrawal 2 minutes ago! Freeze everything right now!",
        "expected_category": "Account",
        "expected_priority": "P1",
        "expected_team": "Account Support",
    },
    {
        "id": "TEST-03",
        "subject": "Missing burger and wrong drink in delivery",
        "body": "My lunch delivery just arrived and the double cheeseburger is completely missing from the bag, and you sent diet cola instead of iced tea. I need this fixed right now.",
        "expected_category": "Order/Delivery",
        "expected_priority": "P2",
        "expected_team": "Operations",
    },
    {
        "id": "TEST-04",
        "subject": "iOS app crashes when opening checkout",
        "body": "Every single time I click 'Proceed to Checkout' on the latest iOS app update (v5.1.0), the entire app crashes back to the home screen so I cannot complete my order.",
        "expected_category": "Bug report",
        "expected_priority": "P2",
        "expected_team": "Engineering",
    },
    {
        "id": "TEST-05",
        "subject": "Feature request for dark theme",
        "body": "Hi team! Your e-commerce site is super easy to use. Could you please consider adding a dark mode option for desktop browsers in a future update? Thanks!",
        "expected_category": "Other",
        "expected_priority": "P4",
        "expected_team": "General Support",
    },
    {
        "id": "TEST-06",
        "subject": "Entire payment checkout returning 500 error",
        "body": "CRITICAL: Our entire storefront checkout API is throwing 500 Internal Server Error for all customers across credit cards and Apple Pay right now. Zero orders are going through!",
        "expected_category": "Bug report",
        "expected_priority": "P1",
        "expected_team": "Engineering",
    },
    {
        "id": "TEST-07",
        "subject": "Refund status for cancelled order from last week",
        "body": "Hello, I cancelled order #88211 four days ago and wanted to check when the $42.50 refund will post back to my debit card.",
        "expected_category": "Billing",
        "expected_priority": "P3",
        "expected_team": "Payments team",
    },
    {
        "id": "TEST-08",
        "subject": "Locked out after changing phone number",
        "body": "I got a new phone number yesterday and now cannot receive the SMS verification code to sign in to my account and check my balance.",
        "expected_category": "Account",
        "expected_priority": "P2",
        "expected_team": "Account Support",
    },
    {
        "id": "TEST-09",
        "subject": "Standard parcel delayed in transit",
        "body": "My e-commerce order #44910 was scheduled for standard delivery yesterday, and tracking hasn't moved from the regional hub in two days. Could you check on it?",
        "expected_category": "Order/Delivery",
        "expected_priority": "P3",
        "expected_team": "Operations",
    },
    {
        "id": "TEST-10",
        "subject": "Store holiday hours inquiry",
        "body": "Hi, what time does your Midtown fast food location open and close on Sunday? Planning to bring a group after a soccer game.",
        "expected_category": "Other",
        "expected_priority": "P4",
        "expected_team": "General Support",
    },
    {
        "id": "TEST-11",
        "subject": "Promo code discount did not deduct",
        "body": "I applied the WELCOME20 promo code on my $60 order, but my receipt shows the full $60 was billed instead of $48. Could you credit the $12 difference?",
        "expected_category": "Billing",
        "expected_priority": "P3",
        "expected_team": "Payments team",
    },
    {
        "id": "TEST-12",
        "subject": "Minor alignment bug on order history page",
        "body": "Just a heads up that on Safari desktop, the 'Download Receipt' button slightly overlaps the order date text on past orders. Everything still works fine when clicked.",
        "expected_category": "Bug report",
        "expected_priority": "P4",
        "expected_team": "Engineering",
    },
    {
        "id": "TEST-13",
        "subject": "KYC verification pending for 5 days",
        "body": "I uploaded my passport and utility bill for KYC verification five days ago and my account status is still 'Under Review'. Can you check if anything else is needed?",
        "expected_category": "Account",
        "expected_priority": "P3",
        "expected_team": "Account Support",
    },
    {
        "id": "TEST-14",
        "subject": "Severe peanut allergen contamination in meal",
        "body": "EMERGENCY: I ordered a strict nut-free allergy meal and received a dish covered in crushed peanuts! My partner had an allergic reaction after one bite. Escalate immediately!",
        "expected_category": "Order/Delivery",
        "expected_priority": "P1",
        "expected_team": "Operations",
    },
    {
        "id": "TEST-15",
        "subject": "ATM failed to dispense cash but debited $300",
        "body": "The partner ATM froze and gave me zero cash, yet $300 was immediately deducted from my checking account! I need that money back today to pay rent.",
        "expected_category": "Billing",
        "expected_priority": "P2",
        "expected_team": "Payments team",
    },
    {
        "id": "TEST-16",
        "subject": "Damaged package and broken item delivered",
        "body": "My coffee grinder arrived with the outer carton crushed and the glass hopper shattered. I attached photos—please arrange a replacement shipment.",
        "expected_category": "Order/Delivery",
        "expected_priority": "P3",
        "expected_team": "Operations",
    },
    {
        "id": "TEST-17",
        "subject": "Password reset email never arrives",
        "body": "I forgot my password and tried 'Forgot Password' three times over the last hour, checked spam, and no reset email has arrived.",
        "expected_category": "Account",
        "expected_priority": "P3",
        "expected_team": "Account Support",
    },
    {
        "id": "TEST-18",
        "subject": "Push notifications delayed by 2 hours",
        "body": "On Android 15, transaction alert push notifications from the app are arriving 2 hours after I swipe my card instead of in real time.",
        "expected_category": "Bug report",
        "expected_priority": "P3",
        "expected_team": "Engineering",
    },
    {
        "id": "TEST-19",
        "subject": "Unauthorized recurring $99 charge on closed account",
        "body": "I closed my account 3 months ago and you just charged my bank account $99.99 today without permission! Refund this unauthorized charge immediately or I will file a chargeback.",
        "expected_category": "Billing",
        "expected_priority": "P2",
        "expected_team": "Payments team",
    },
    {
        "id": "TEST-20",
        "subject": "Compliment for amazing customer service",
        "body": "I just wanted to leave positive feedback—your courier waited patiently in the rain and everything arrived piping hot. Best delivery experience this month!",
        "expected_category": "Other",
        "expected_priority": "P4",
        "expected_team": "General Support",
    },
]


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    sample_df = pd.DataFrame(SAMPLE_TICKETS)
    sample_path = DATA_DIR / "sample_tickets.csv"
    sample_df.to_csv(sample_path, index=False)

    test_df = pd.DataFrame(LABELED_TEST_SET)
    test_path = DATA_DIR / "labeled_test_set.csv"
    test_df.to_csv(test_path, index=False)

    print(f"Generated {len(sample_df)} sample tickets -> {sample_path}")
    print(f"Generated {len(test_df)} labeled test tickets -> {test_path}")


if __name__ == "__main__":
    main()
