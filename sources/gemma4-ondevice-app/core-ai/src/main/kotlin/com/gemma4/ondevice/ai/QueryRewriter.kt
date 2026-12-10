package com.gemma4.ondevice.ai

import kotlinx.serialization.EncodeDefault
import kotlinx.serialization.ExperimentalSerializationApi
import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.Json

/** Step 1 input. It deliberately has no profile field: `LocalProfileStore` data cannot reach a query. */
data class RewriteInput(
    val utterance: String,
    val poiCategory: String?,
    val domainTag: DomainTag?,
    val deliveredSummaries: List<String>,
    val locale: AppLocale = AppLocale.KO,
)

/** `domain_tag` values allowed by OpenAPI v2.0.0; null means search every domain. */
@Serializable
enum class DomainTag {
    @SerialName("finance_legal_proc") FINANCE_LEGAL_PROC,
    @SerialName("legal_statute") LEGAL_STATUTE,
    @SerialName("corporate_dart") CORPORATE_DART;

    /** The GLOSSARY / contract spelling, e.g. `corporate_dart`. */
    val wire: String get() = serializer().descriptor.getElementName(ordinal)

    companion object {
        /** Parses a `domain_tag` wire value; anything outside the contract enum is null. */
        fun fromWire(value: String): DomainTag? = entries.firstOrNull { it.wire == value }
    }
}

/** `DestinationMatch.rule` (contract v2.2.0): what tied the destination to the RAG corpus. */
@Serializable
enum class MatchRule {
    @SerialName("entity") ENTITY,
    @SerialName("category") CATEGORY,
    @SerialName("none") NONE,
}

/**
 * The gateway's `DestinationMatch` from a prefetch response: an entity name, a category key and an index version,
 * nothing about the user. v2.4.0 sends it back unchanged with that prefetch's related questions (H-T076).
 */
@Serializable
data class DestinationMatch(
    val rule: MatchRule,
    val entity: String? = null,
    @SerialName("poi_category") val poiCategory: String? = null,
    @SerialName("index_version") val indexVersion: Int? = null,
)

/** `match_origin` (contract v2.7.0, H-T213-ORIGIN): a checked related question or a passenger's own question in the same trip. */
@Serializable
enum class MatchOrigin {
    @SerialName("suggestion") SUGGESTION,
    @SerialName("direct") DIRECT,
}

/**
 * Zero-PII body of `POST /api/v1/qa` (contract v2.8.0). The four search keys always leave the device; [match] goes
 * only with a related question or a question asked in a trip that has one, and [matchOrigin] says which. Both are left
 * out of the body otherwise. [question] goes only with a follow-up: the words asked now, which the gateway judges
 * scope and evidence on while it searches [query], history included (T-213).
 */
@OptIn(ExperimentalSerializationApi::class)
@Serializable
data class QaRequest(
    val query: String,
    @SerialName("poi_category") val poiCategory: String?,
    @SerialName("domain_tag") val domainTag: DomainTag?,
    @SerialName("top_k") val topK: Int = DEFAULT_TOP_K,
    @EncodeDefault(EncodeDefault.Mode.NEVER) val match: DestinationMatch? = null,
    @SerialName("match_origin") @EncodeDefault(EncodeDefault.Mode.NEVER) val matchOrigin: MatchOrigin? = null,
    @EncodeDefault(EncodeDefault.Mode.NEVER) val question: String? = null,
) {
    companion object {
        const val DEFAULT_TOP_K = 3
        private val json = Json { encodeDefaults = true }

        fun serialize(request: QaRequest): String = json.encodeToString(serializer(), request)
    }
}

/** Why a query was built the way it was: `follow_up` only when a previous summary was joined into an elliptical utterance. */
enum class RewriteIntent(val code: String) { STANDALONE("standalone"), FOLLOW_UP("follow_up") }

/**
 * The five Zero-PII patterns, in the order scrubbing applies them. [code] names the trace attribute `pii.removed.<code>`.
 * The gateway's pii.QUERY holds these same strings, character for character, and both pass every row of
 * contracts/pii-scrub-cases.json (T-125, ADR-050):
 * - [0-9], not \d: \d is ASCII on the JVM but Unicode on Android's ICU and in Python, so full-width digits are
 *   folded to ASCII first and no pattern depends on the engine.
 * - digit lookarounds, not \b: Hangul is a word character, so \b misses "010-1234-5678로" (H-T115-PII).
 * - ASCII letters, not \w: ICU and Python \w also match Hangul and would eat the words around an email.
 * - phone and resident numbers come spaced, dotted or with +82 from speech-to-text (T-123, T-124).
 * - a YYYY-MM-DD date is not an account number: it stays, so a disclosure or statute question keeps its date.
 */
enum class PiiKind(val code: String, internal val pattern: Regex) {
    // the lookbehind starts a match only where a local-part run starts: linear on a long run without '@' (H-T208-PII-REGEX)
    EMAIL("email", Regex("""(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+\.[A-Za-z0-9.-]+""")),
    PHONE("phone", Regex("""(?<![0-9])(?:\+82[-. ]?0?|0)1[016789](?: ?[-.] ?| )?[0-9]{3,4}(?: ?[-.] ?| )?[0-9]{4}(?![0-9])""")),
    RRN("rrn", Regex("""(?<![0-9])[0-9]{6}[- ]?[1-8][0-9]{6}(?![0-9])""")),
    ACCOUNT("account", Regex("""(?<![0-9])(?!(?:19|20)[0-9]{2}-(?:0?[1-9]|1[0-2])-(?:0?[1-9]|[12][0-9]|3[01])(?![-0-9]))[0-9]{2,6}(?:-[0-9]{2,6}){2,}(?![0-9])""")),
    DIGITS("digits", Regex("""(?<![0-9])[0-9]{10,}(?![0-9])""")),
}

/**
 * Step 1 result: the Zero-PII [request], and what happened on the way for the trace. [translated] is true only when an
 * en→ko translation was accepted; [piiRemoved] counts what was taken out of the utterance, never the text.
 */
data class Rewrite(val request: QaRequest, val intent: RewriteIntent, val translated: Boolean, val piiRemoved: Map<PiiKind, Int>)

fun interface QueryRewriter {
    suspend fun rewrite(input: RewriteInput): Rewrite
}

/**
 * Step 1 skeleton. shortcut: elliptical follow-ups are detected by length and leading markers, not intent;
 * replace with the Gemma 4 E2B `ondevice_query_rewrite` SFT model in T-028.
 */
class RuleQueryRewriter(private val translator: Translator = Translator.NONE) : QueryRewriter {
    override suspend fun rewrite(input: RewriteInput): Rewrite {
        val raw = input.utterance.trim()
        // Scrub first so PII never reaches the translation model either.
        val utterance = scrubPii(raw)
        val translation = if (input.locale == AppLocale.KO) null else {
            // A search query stays short like a spoken line. The source here is English, so the gate is the numeric
            // check and the corpus terms (T-152); the T-135 scorer reads entities from a Korean source only.
            translator.translateOrKeep(listOf(utterance), input.locale, AppLocale.KO, OutputLayer.VOICE).single()
                ?.takeIf { ko -> preservesEntities(utterance, ko) && termsIn(utterance).all { it.keptIn(ko) } }
        }
        val korean = translation ?: utterance
        val previous = input.deliveredSummaries.lastOrNull()
        val followUp = previous != null && isElliptical(utterance)
        val query = if (followUp) listOfNotNull(input.poiCategory, previous, korean).joinToString(" ") else korean
        return Rewrite(
            // The contract refuses an empty question; words that were all PII leave the field out.
            QaRequest(scrubPii(query), input.poiCategory, input.domainTag, question = if (followUp) scrubPii(korean).ifEmpty { null } else null),
            if (followUp) RewriteIntent.FOLLOW_UP else RewriteIntent.STANDALONE,
            translated = translation != null,
            piiRemoved = countPii(raw),
        )
    }

    private fun isElliptical(utterance: String) =
        utterance.length <= SHORT_FOLLOW_UP || FOLLOW_UP_MARKERS.any { utterance.startsWith(it, ignoreCase = true) }

    companion object {
        private const val SHORT_FOLLOW_UP = 12
        private val FOLLOW_UP_MARKERS = listOf("그럼", "그러면", "거기", "그거", "그건", "그곳", "what about", "and ", "then ")
        private fun asciiDigits(text: String) = text.map { if (it in '０'..'９') '0' + (it - '０') else it }.joinToString("")

        /** Removes emails, phone, resident registration, account-style and long digit runs; keeps short numbers like 10분. */
        fun scrubPii(text: String): String =
            PiiKind.entries.fold(asciiDigits(text)) { acc, kind -> kind.pattern.replace(acc, "") }.replace(Regex("""\s+([,.?!])"""), "$1").replace(Regex("""\s+"""), " ").trim()

        /** Matches per kind, counted in the order [scrubPii] applies them: an earlier kind removes what a later one would match. */
        fun countPii(text: String): Map<PiiKind, Int> {
            var rest = asciiDigits(text)
            return buildMap {
                for (kind in PiiKind.entries) {
                    val found = kind.pattern.findAll(rest).count()
                    if (found > 0) put(kind, found)
                    rest = kind.pattern.replace(rest, "")
                }
            }
        }
    }
}
