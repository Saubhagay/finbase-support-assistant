const TOPICS = [
  ['Fixed deposits', 'What is the 1 year FD rate for senior citizens?'],
  ['Payments and UPI', 'My UPI payment failed but money was debited. When do I get it back?'],
  ['Credit cards', 'Compare the annual fees of the Neo, Luxe and Metal cards.'],
  ['Savings account', 'How many free ATM withdrawals do I get each month?'],
  ['Personal loans', 'What is the foreclosure charge if I close my loan in 18 months?'],
  ['KYC and security', 'What do I need to have ready for Video KYC?'],
]

export default function Topics({ onPick }) {
  return (
    <section className="topics">
      <h1>What do you need help with?</h1>
      <p>Answers come from FinBase policy documents, and each one shows where it was found.</p>
      <ul>
        {TOPICS.map(([topic, question]) => (
          <li key={topic}>
            <button type="button" onClick={() => onPick(question)}>
              <span>{topic}</span>
              {question}
            </button>
          </li>
        ))}
      </ul>
    </section>
  )
}
