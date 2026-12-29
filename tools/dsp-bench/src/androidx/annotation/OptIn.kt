package androidx.annotation

/**
 * dsp-bench stub: the Maven androidx.annotation jar ships no classes, media3 code
 * references @OptIn(UnstableApi::class) at compile time.
 */
@Target(
    AnnotationTarget.CLASS,
    AnnotationTarget.PROPERTY,
    AnnotationTarget.FIELD,
    AnnotationTarget.CONSTRUCTOR,
    AnnotationTarget.FUNCTION,
    AnnotationTarget.PROPERTY_GETTER,
    AnnotationTarget.PROPERTY_SETTER,
    AnnotationTarget.TYPEALIAS,
)
@Retention(AnnotationRetention.BINARY)
annotation class OptIn(vararg val markerClass: kotlin.reflect.KClass<*>)
