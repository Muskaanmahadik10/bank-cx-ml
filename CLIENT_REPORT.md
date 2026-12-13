# Customer service and retention: what the models can do for you

*One-page summary for a branch or service manager. Portfolio case study on public data: the messages and
customers are from public datasets, not from your bank, and the money figures use example assumptions.*

## The two questions

1. **Can incoming customer messages be sent to the right team automatically?** Today an agent reads each
   message and forwards it. We trained a model that reads the message, picks one of 77 request types
   (for example "card has not arrived" or "transfer not received") and sends it to one of 7 teams.
   When the model is unsure, the message goes to a person as it does today.
2. **Which customers are likely to leave, and whom should we call with a limited budget?** We trained a
   model that gives each customer a probability of leaving and the three main factors behind it, and a
   calculator that turns that into a call list that fits the budget.

## Key figures

<!-- KEYFIGURES:START -->
- **Message routing:** on 3,080 test messages from a public banking dataset, the system sorted between **90 % and 92 %** of messages on its own (95 % range), and **95-96 %** of those got the exact request type right (about 99 % reached the right team). The rest, the ones it was unsure about, go to a person.
- **Agent time:** with our example costs, triage would take about **0.4 minutes per message** instead of 2 (range 0.4-0.5).
- **Customers at risk of leaving:** calling the 10 % of customers the model ranks highest reaches **42 %** of the people who actually left (10 % if you pick at random).
- **Campaign value (simulation with example numbers):** with a EUR 20,000 budget on 2,000 test customers, the model's call list comes out at about **EUR 30,741** of customer value kept after costs (range EUR 25,275 to EUR 35,990), and EUR 33,641 to EUR 44,858 more than calling the same number of customers at random. This assumes a call keeps 20 % of would-be leavers; the call list as made stops paying off below about **7.9 %** (a smaller list re-made for the lower rate still pays down to 3 %).
<!-- KEYFIGURES:END -->

## What we recommend

- **Start message routing as a suggestion, not a decision.** For four weeks, let agents see the suggested
  team and confirm or correct it. Use those corrections to check the accuracy on your own messages, which
  will be longer and messier than the test data, and to set the "send to a person" level.
- **Treat the retention numbers as a plan to test, not a forecast.** The biggest unknown is how many
  would-be leavers a call actually keeps. Run the first campaign with a randomly chosen group that is *not*
  called, so that number can be measured. Then put your real costs and margins into the calculator.
- **Keep people in the loop.** The reasons shown for each customer describe the model's score, not the
  customer's actual motive. Use them to prepare the conversation, not to decide what the customer wants.

## What this does not cover

Languages other than English, messages with several requests, data protection review, links to your CRM or
ticketing system, and ongoing monitoring. Each needs agreement with your IT, compliance and data-protection
teams before any live use.

*Technical details: [README](README.md) and [model card](MODEL_CARD.md).*
