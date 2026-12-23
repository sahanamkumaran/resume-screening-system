"""Test the current and candidate models on jobs not used to choose them."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from compare_models import mean_precision

# Each job: four poor resumes, then two good ones.
UNSEEN_CASES = [
    ("Android developer: Kotlin, mobile apps, REST integration.",
     ["Sold Android phones and explained mobile apps to customers.",
      "Wrote reviews of Kotlin books for a tech magazine.",
      "Repaired cracked phone screens and batteries.",
      "Built accounting macros in Excel."],
     ["Published a food delivery app on the Play Store.",
      "Connected a phone app to a payment server and fixed crashes."]),
    ("Data engineer: ETL pipelines, Spark, data warehousing.",
     ["Warehouse supervisor tracking stock data on paper.",
      "Attended a one-day seminar on Spark and ETL.",
      "Laid water pipelines for a construction firm.",
      "Designed social media banners."],
     ["Scheduled nightly jobs that load sales records into Snowflake.",
      "Processed billions of log rows with PySpark for reporting."]),
    ("Cybersecurity analyst: threat detection, incident response, network security.",
     ["Security guard responding to incidents at a shopping mall.",
      "Marketing writer for a network security product.",
      "Installed office printers and replaced cables.",
      "Taught basic computer typing classes."],
     ["Investigated suspicious logins in Splunk and isolated infected laptops.",
      "Tuned firewall rules and traced a phishing attack."]),
    ("QA automation engineer: Selenium, test scripts, regression testing.",
     ["Food quality inspector testing samples in a laboratory.",
      "HR executive hiring Selenium and regression testing staff.",
      "Data entry operator typing invoices.",
      "Created logos for software startups."],
     ["Wrote browser scripts that check the checkout flow on every release.",
      "Built a pytest suite that catches broken features before deployment."]),
    ("Cloud engineer: AWS, infrastructure as code, monitoring.",
     ["Meteorologist monitoring cloud formations.",
      "Purchased office infrastructure and furniture.",
      "Passed a quiz about AWS service names.",
      "Edited videos for a travel channel."],
     ["Provisioned servers with Terraform and set up CloudWatch alarms.",
      "Moved a company website to EC2 with automatic scaling."]),
    ("Embedded systems engineer: C, microcontrollers, sensors.",
     ["Electronics shop cashier selling sensors and microcontrollers.",
      "Scored a C grade in an embedded systems course.",
      "Wired household lighting and fans.",
      "Managed a hotel reception desk."],
     ["Programmed an STM32 board to read temperature over I2C.",
      "Wrote firmware for a battery-powered soil moisture monitor."]),
]

MODELS = [
    "sentence-transformers/all-MiniLM-L6-v2",
    "sentence-transformers/all-mpnet-base-v2",
]


def main():
    for model_name in MODELS:
        score = mean_precision(model_name, UNSEEN_CASES)
        print(f"{model_name}: unseen = {score:.2f}")


if __name__ == "__main__":
    main()