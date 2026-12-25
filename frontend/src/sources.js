/** "Section 6.2: Foreclosure Charges & Rules, page 3" or "FAQ Q001 on Section 6.2, page 9". */
export function sourceTitle({ faq, section, page }) {
  const inDirectory = section.includes('FAQ Directory')
  const name = faq ? `FAQ ${faq}${inDirectory ? '' : ` on ${section.split(':')[0]}`}` : section
  return `${name}, page ${page}`
}
