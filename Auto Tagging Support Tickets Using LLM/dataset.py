import pandas as pd
import random
import os

CATEGORIES = ["Billing", "Technical Support", "Bug Report", "Feature Request", "Account Access"]

TICKET_TEMPLATES = {
    "Billing": [
        "I was charged twice for my subscription this month. Can you please issue a refund for the duplicate charge?",
        "I need to update my credit card details on file. Where can I find the billing portal?",
        "Why did the price of my plan increase without any notification? Please clarify.",
        "Could you send me the invoice for my payment on May 15th? I haven't received it in my email.",
        "I would like to cancel my premium subscription. How do I downgrade to the free tier?",
        "My account says my payment failed, but the money was deducted from my bank account. Help!",
        "Is there an annual subscription plan? I want to switch to save some money.",
        "I am being billed for a service I never signed up for. Please investigate and refund immediately.",
        "Do you offer any discounts for non-profit organizations or students?",
        "My subscription renewed automatically, but I wanted to cancel it. Can I get a refund?"
    ],
    "Technical Support": [
        "The API response is extremely slow today. It is taking over 5 seconds to respond to simple requests.",
        "How do I configure the webhook integration with our external CRM? Is there documentation?",
        "I'm trying to connect my database, but I get a timeout error. Our firewall is open.",
        "Our team is experiencing high latency when uploading files via the API. Is there a size limit?",
        "The webhook signature verification keeps failing. Are the keys rotated?",
        "How do I set up custom domain SSL certificates for our hosted pages?",
        "I'm trying to export our logs, but the export utility hangs at 50% for hours.",
        "Where can I find the IP addresses of your servers to whitelist them in our security group?",
        "The developer console is showing CORS errors when we try to fetch data from our client-side app.",
        "We need to migrate our database from US-East to EU-West. What is the recommended downtime procedure?"
    ],
    "Bug Report": [
        "The checkout button on the billing page is completely unresponsive. I click it and nothing happens.",
        "Every time I try to upload a JPEG image for my profile picture, the app crashes with a 500 server error.",
        "The dashboard charts are displaying incorrect dates. They seem to be in UTC instead of my local time zone.",
        "The search bar returns zero results even when I search for exact matches that definitely exist.",
        "There is a UI overlapping issue on the settings page when viewed on mobile screens. The text runs off the screen.",
        "When I try to export my report to PDF, it generates a blank document with only the header.",
        "The notifications toggle button resets to 'off' every time I refresh the settings page.",
        "The password reset link in the email is broken and shows a '404 Page Not Found' error.",
        "When I invite a new user, they receive the invite, but clicking the accept link says 'Invitation Expired' immediately.",
        "The dark mode theme has poor contrast. Text is gray on a black background and unreadable."
    ],
    "Feature Request": [
        "It would be amazing if you could add a Slack integration so we can receive notifications directly in our channel.",
        "Can we get an option to export our analytics dashboard data directly to a CSV file?",
        "Please add support for dark mode. My eyes hurt when working late at night.",
        "We need a bulk user import feature via CSV to onboard our large team easily.",
        "Are you planning to support multi-factor authentication (MFA) using physical security keys like YubiKey?",
        "It would be very helpful if we could schedule automated weekly PDF reports sent to our email inbox.",
        "Please add a tag filtering option to the ticket dashboard so we can categorize issues.",
        "We would love to see a chat widget that we can embed directly on our website for customer support.",
        "Could you add keyboard shortcuts for quick navigation between different tabs in the app?",
        "Is it possible to add custom fields to the user profile table? We want to track department names."
    ],
    "Account Access": [
        "I forgot my password and the password reset email is not arriving in my inbox. Yes, I checked spam.",
        "My account has been locked due to too many failed login attempts. Can you please unlock it?",
        "I am trying to log in but I am not receiving the MFA verification code on my registered mobile number.",
        "I need to change the primary email address associated with my admin account.",
        "Our former employee has left the company. How can we disable their account and transfer ownership?",
        "I keep getting an 'Unauthorized Access' error when I try to log into the developer dashboard.",
        "Can you help me reset my 2FA? I lost my phone and don't have the backup recovery codes.",
        "My login session expires too quickly. Is there a way to stay logged in for 30 days?",
        "I received a notification that my account was logged into from another country. I want to secure it.",
        "I'm trying to register a new account, but it says my email is already in use, although I've never signed up."
    ]
}

def generate_dataset(num_samples_per_category=20, output_path="support_tickets.csv"):
    """
    Generates a synthetic dataset of support tickets by sampling and slightly modifying templates.
    """
    tickets = []
    
    ticket_id_counter = 1
    
    # Let's generate samples
    for category in CATEGORIES:
        templates = TICKET_TEMPLATES[category]
        for i in range(num_samples_per_category):
            # Pick a template
            template = templates[i % len(templates)]
            
            # Add some slight variation or noise to make it realistic
            lead_in = random.choice([
                "", 
                "Hi, ", 
                "Hello support team, ", 
                "URGENT: ", 
                "Quick question: ", 
                "Please help. ",
                "I am having an issue: "
            ])
            
            sign_off = random.choice([
                "", 
                " Thanks!", 
                " Regard, Customer.", 
                " Please reply ASAP.", 
                " Hope to hear back soon.", 
                " Thank you for your support."
            ])
            
            text = f"{lead_in}{template}{sign_off}"
            
            tickets.append({
                "Ticket ID": f"ST-{ticket_id_counter:03d}",
                "Text": text.strip(),
                "True Tag": category
            })
            ticket_id_counter += 1
            
    # Shuffle the dataset
    random.shuffle(tickets)
    
    df = pd.DataFrame(tickets)
    df.to_csv(output_path, index=False)
    print(f"Generated {len(df)} support tickets and saved to {output_path}")
    return df

if __name__ == "__main__":
    generate_dataset()
