"""
Data Generation Module - Generate synthetic support tickets
"""
import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta

# Templates for different ticket categories
TICKET_TEMPLATES = {
    'billing': [
        "I was charged twice for my subscription this month. Can you help?",
        "My credit card was charged but I don't see the service activated.",
        "I need a refund for the duplicate charge on my account.",
        "Why was I billed {} when my plan is only {}?",
        "There's an unexpected charge of {} on my statement.",
        "I was charged after canceling my subscription.",
        "The billing amount doesn't match what was quoted.",
        "My invoice shows incorrect charges for last month.",
        "I need clarification on the charges on my latest bill.",
        "Can you explain the {} charge on my account?"
    ],
    'payment': [
        "My payment failed but I have sufficient funds. What happened?",
        "I can't update my payment method in the account settings.",
        "Payment is declined but my card is valid and active.",
        "Need to change my payment card before the next billing cycle.",
        "Why does the payment keep getting rejected?",
        "I want to switch from credit card to PayPal payment.",
        "The payment gateway is showing an error.",
        "Can you help me set up automatic payments?",
        "My payment went through but service is still suspended.",
        "Unable to complete payment checkout process."
    ],
    'security': [
        "I think my account has been hacked. Please help immediately!",
        "Someone is accessing my account from an unknown location.",
        "I received a suspicious email claiming to be from your company.",
        "Can you enable two-factor authentication on my account?",
        "I need to change my security questions.",
        "There are login attempts from {} that aren't me.",
        "I want to review my account's recent activity log.",
        "How can I make my account more secure?",
        "I'm concerned about data privacy and security.",
        "Can you verify if my account information has been compromised?"
    ],
    'account_access': [
        "I can't log into my account. It says invalid credentials.",
        "My account seems to be locked after multiple login attempts.",
        "I'm unable to access my dashboard after logging in.",
        "Getting 'access denied' error when trying to log in.",
        "My username and password aren't being recognized.",
        "Account login page is not loading properly.",
        "I forgot my username. How can I retrieve it?",
        "Can't access account from my mobile device.",
        "Login button is not working on the website.",
        "I'm stuck on the login screen and can't proceed."
    ],
    'password_reset': [
        "I forgot my password and need to reset it.",
        "Password reset email is not arriving in my inbox.",
        "The password reset link has expired. Can you send a new one?",
        "I can't reset my password - the link doesn't work.",
        "Need help changing my password for security reasons.",
        "Password reset page is showing an error message.",
        "I didn't receive the verification code for password reset.",
        "How do I reset my password without access to email?",
        "The new password I'm trying to set is not being accepted.",
        "Reset password link redirects to wrong page."
    ],
    'refund': [
        "I want a refund for my last purchase. Not satisfied with service.",
        "How long does a refund take to process?",
        "I requested a refund {} days ago but haven't received it.",
        "Can I get a full refund? The product doesn't meet expectations.",
        "I was charged incorrectly and need an immediate refund.",
        "Refund policy says {} days but it's been longer.",
        "I canceled within the trial period. When will I get refunded?",
        "Need to know the status of my refund request #{}.",
        "Can I get a partial refund for the unused portion?",
        "The refund amount received is less than expected."
    ],
    'shipping': [
        "My order hasn't arrived yet. It's been {} days.",
        "Where is my package? Tracking number shows no updates.",
        "I received the wrong item in my shipment.",
        "The delivery was marked as completed but I didn't receive it.",
        "Can you expedite my shipping? I need it urgently.",
        "My package arrived damaged. What should I do?",
        "I need to change my shipping address before delivery.",
        "Tracking information hasn't updated in {} days.",
        "Can I upgrade to express shipping for my pending order?",
        "The package was delivered to the wrong address."
    ],
    'product_inquiry': [
        "What are the features included in the {} plan?",
        "Can you tell me more about the {} product?",
        "Is there a comparison chart for your different plans?",
        "Does the product support {} functionality?",
        "I'm interested in the enterprise version. What's included?",
        "What's the difference between {} and {} plans?",
        "Do you offer educational discounts for students?",
        "Can I try the product before purchasing?",
        "What integrations are available with {}?",
        "Is there a mobile app version available?"
    ],
    'general_question': [
        "How do I get started with your service?",
        "What payment methods do you accept?",
        "Do you offer customer support in {}?",
        "What are your business hours for support?",
        "Can I use the service in multiple countries?",
        "Do you have a referral program?",
        "How can I contact your sales team?",
        "Is there documentation or user guides available?",
        "What's your data retention policy?",
        "Do you offer training sessions for new users?"
    ],
    'bug_report': [
        "I found a bug: {} is not working correctly.",
        "The application crashes when I try to {}.",
        "Error message appears when clicking on {}.",
        "Feature {} is broken in the latest update.",
        "I'm experiencing a glitch with {} functionality.",
        "The {} button doesn't respond when clicked.",
        "Data is not saving properly in the {} section.",
        "Getting error code {} repeatedly.",
        "The interface is freezing when I {}.",
        "Notification system is sending duplicate alerts."
    ],
    'technical_issue': [
        "I'm having technical difficulties with {}.",
        "The website/app keeps crashing randomly.",
        "I can't upload files - getting error message.",
        "Slow performance when using {} feature.",
        "Integration with {} is not working.",
        "API connection keeps timing out.",
        "Dashboard is not loading any data.",
        "Export function is generating corrupt files.",
        "Mobile app is not syncing with web version.",
        "Getting 'server error' message frequently."
    ],
    'cancellation': [
        "I want to cancel my subscription immediately.",
        "How do I cancel my account and delete all data?",
        "I'd like to cancel but keep my data for {} days.",
        "Can you cancel my subscription but not close the account?",
        "I'm canceling due to {}. Is there anything you can do?",
        "What happens to my data after cancellation?",
        "Can I cancel and get a pro-rated refund?",
        "I want to cancel the auto-renewal but keep current service.",
        "How much notice is required to cancel my plan?",
        "I'm switching to a competitor. Please cancel my account."
    ],
    'feature_request': [
        "Can you add {} feature to the product?",
        "It would be great if you could implement {}.",
        "I'd like to suggest a new feature: {}.",
        "Is there a plan to add {} functionality?",
        "Many users want {} - please consider adding it.",
        "The product would be better with {} capability.",
        "Could you integrate with {} service?",
        "I need {} feature for my workflow. When will it be available?",
        "Please add {} to the roadmap.",
        "Is there a way to request priority development of {}?"
    ],
    'feedback': [
        "I love the new {} update! Great work!",
        "The customer service experience has been excellent.",
        "I'm very satisfied with {}. Keep it up!",
        "The {} feature needs improvement. Here's why...",
        "Overall happy but {} could be better.",
        "I have some suggestions to improve user experience.",
        "Great product but the {} is confusing.",
        "Fantastic support from your team. Thank you!",
        "The recent changes to {} are not user-friendly.",
        "I appreciate the quick response to my previous issue."
    ],
    'data_breach': [
        "I received a notification about a data breach. Is my information safe?",
        "Was there a security incident? I saw news about your company.",
        "Have you had any data breaches recently?",
        "I'm concerned about my personal information after reading about {}.",
        "Can you confirm if my data was compromised in the recent breach?",
        "What steps are you taking to protect user data?",
        "I want to know if my credit card information was exposed.",
        "Was my account affected by the security incident?",
        "I need details about the extent of the data breach.",
        "How can I protect myself after this security issue?"
    ]
}

# Variations to make tickets more realistic
VARIATIONS = {
    'urgency': ['URGENT: ', 'ASAP - ', 'Priority: ', ''],
    'greeting': ['Hi, ', 'Hello, ', 'Hey, ', 'Dear Support, ', ''],
    'closing': [' Thanks!', ' Please help.', ' Thank you.', ' Regards.', ''],
    'emotion': [' I\'m frustrated.', ' This is very concerning.', ' Please resolve quickly.', ''],
}


def generate_ticket(category):
    """Generate a single realistic support ticket"""
    # Select template
    template = random.choice(TICKET_TEMPLATES[category])
    
    # Fill in placeholders - count how many
    placeholder_count = template.count('{}')
    
    if placeholder_count > 0:
        replacements = []
        
        if 'billing' in category or 'refund' in category:
            replacements = [random.choice(['$99.99', '$49.99', '$199.99', '$29.99']) for _ in range(placeholder_count)]
        elif 'days' in template or category == 'shipping':
            replacements = [str(random.randint(3, 30)) for _ in range(placeholder_count)]
        elif category == 'product_inquiry':
            replacements = [random.choice(['Premium', 'Basic', 'Enterprise', 'Pro']) for _ in range(placeholder_count)]
        elif category == 'bug_report' or category == 'technical_issue':
            replacements = [random.choice(['upload feature', 'dashboard', 'export function', 'login page', 'settings']) for _ in range(placeholder_count)]
        elif category == 'security':
            replacements = [random.choice(['Russia', 'China', 'Unknown Location', 'New York']) for _ in range(placeholder_count)]
        elif category == 'feature_request':
            replacements = [random.choice(['dark mode', 'export to PDF', 'mobile app', 'API access', '2FA']) for _ in range(placeholder_count)]
        else:
            replacements = [random.choice(['feature', 'item', 'service', 'product']) for _ in range(placeholder_count)]
        
        template = template.format(*replacements)
    
    # Add variations
    urgency = random.choice(VARIATIONS['urgency'])
    greeting = random.choice(VARIATIONS['greeting'])
    closing = random.choice(VARIATIONS['closing'])
    emotion = random.choice(VARIATIONS['emotion']) if random.random() < 0.3 else ''
    
    ticket = f"{urgency}{greeting}{template}{emotion}{closing}"
    
    return ticket


def generate_dataset(num_tickets=1000, balanced=True, output_file=None):
    """
    Generate a synthetic dataset of support tickets
    
    Args:
        num_tickets: Number of tickets to generate
        balanced: If True, generate equal tickets per category
        output_file: Path to save CSV file (optional)
    
    Returns:
        pandas DataFrame with columns: text, category
    """
    categories = list(TICKET_TEMPLATES.keys())
    
    tickets_data = []
    
    if balanced:
        tickets_per_category = num_tickets // len(categories)
        for category in categories:
            for _ in range(tickets_per_category):
                ticket_text = generate_ticket(category)
                tickets_data.append({
                    'text': ticket_text,
                    'category': category
                })
    else:
        # Random distribution
        for _ in range(num_tickets):
            category = random.choice(categories)
            ticket_text = generate_ticket(category)
            tickets_data.append({
                'text': ticket_text,
                'category': category
            })
    
    df = pd.DataFrame(tickets_data)
    
    # Shuffle
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    # Save if output file provided
    if output_file:
        df.to_csv(output_file, index=False)
        print(f"Dataset saved to {output_file}")
        print(f"Total tickets: {len(df)}")
        print(f"\nCategory distribution:")
        print(df['category'].value_counts())
    
    return df


def add_timestamps(df, days_back=30):
    """Add timestamp column to simulate ticket creation time"""
    end_date = datetime.now()
    start_date = end_date - timedelta(days=days_back)
    
    timestamps = []
    for _ in range(len(df)):
        random_date = start_date + timedelta(
            days=random.randint(0, days_back),
            hours=random.randint(0, 23),
            minutes=random.randint(0, 59)
        )
        timestamps.append(random_date)
    
    df['timestamp'] = timestamps
    df = df.sort_values('timestamp').reset_index(drop=True)
    
    return df


def split_train_test(df, test_size=0.2, stratify=True):
    """Split dataset into training and testing sets"""
    from sklearn.model_selection import train_test_split
    
    if stratify:
        train_df, test_df = train_test_split(
            df, test_size=test_size, random_state=42, stratify=df['category']
        )
    else:
        train_df, test_df = train_test_split(
            df, test_size=test_size, random_state=42
        )
    
    return train_df, test_df


if __name__ == "__main__":
    # Example usage
    print("Generating 1000 support tickets...")
    df = generate_dataset(
        num_tickets=1000,
        balanced=True,
        output_file='data/tickets_dataset_large.csv'
    )
    
    print("\nSample tickets:")
    print(df.head(10))
    
    # Generate train/test split
    train_df, test_df = split_train_test(df)
    train_df.to_csv('data/train_tickets.csv', index=False)
    test_df.to_csv('data/test_tickets.csv', index=False)
    print(f"\nTrain set: {len(train_df)} tickets")
    print(f"Test set: {len(test_df)} tickets")
