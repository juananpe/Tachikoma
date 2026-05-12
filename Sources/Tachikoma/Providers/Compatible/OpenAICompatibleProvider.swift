import Foundation
#if canImport(FoundationNetworking)
import FoundationNetworking
#endif

/// A Sendable, Codable JSON-compatible value for extra body parameters.
public enum ExtraBodyValue: Sendable, Codable {
    case string(String)
    case bool(Bool)
    case int(Int)
    case double(Double)

    /// Convert to a raw Any value for JSONSerialization.
    public var rawValue: Any {
        switch self {
        case let .string(value): value
        case let .bool(value): value
        case let .int(value): value
        case let .double(value): value
        }
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.singleValueContainer()
        if let bool = try? container.decode(Bool.self) {
            self = .bool(bool)
        } else if let int = try? container.decode(Int.self) {
            self = .int(int)
        } else if let double = try? container.decode(Double.self) {
            self = .double(double)
        } else if let string = try? container.decode(String.self) {
            self = .string(string)
        } else {
            throw DecodingError.dataCorruptedError(
                in: container,
                debugDescription: "Unsupported JSON value type")
        }
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.singleValueContainer()
        switch self {
        case let .string(value): try container.encode(value)
        case let .bool(value): try container.encode(value)
        case let .int(value): try container.encode(value)
        case let .double(value): try container.encode(value)
        }
    }
}

/// Provider for OpenAI-compatible APIs
@available(macOS 13.0, iOS 16.0, watchOS 9.0, tvOS 16.0, *)
public final class OpenAICompatibleProvider: ModelProvider {
    public let modelId: String
    public let baseURL: String?
    public let apiKey: String?
    public let additionalHeaders: [String: String]
    public let extraBody: [String: ExtraBodyValue]?
    public let capabilities: ModelCapabilities
    private let session: URLSession

    public init(
        modelId: String,
        baseURL: String,
        configuration: TachikomaConfiguration,
        apiKey: String? = nil,
        additionalHeaders: [String: String] = [:],
        extraBody: [String: ExtraBodyValue]? = nil,
        session: URLSession = .shared,
    ) throws {
        self.modelId = modelId
        self.baseURL = baseURL
        self.additionalHeaders = additionalHeaders
        self.extraBody = extraBody
        self.session = session

        // Try explicit provider key, then configuration, then common environment variable patterns.
        if let key = apiKey {
            self.apiKey = key
        } else if let key = configuration.getAPIKey(for: .custom("openai_compatible")) {
            self.apiKey = key
        } else if
            let key = ProcessInfo.processInfo.environment["OPENAI_COMPATIBLE_API_KEY"] ??
            ProcessInfo.processInfo.environment["API_KEY"]
        {
            self.apiKey = key
        } else {
            self.apiKey = nil // Some compatible APIs don't require keys
        }

        self.capabilities = ModelCapabilities(
            supportsVision: false,
            supportsTools: true,
            supportsStreaming: true,
            contextLength: 128_000,
            maxOutputTokens: 4096,
        )
    }

    public func generateText(request: ProviderRequest) async throws -> ProviderResponse {
        // Use OpenAI-compatible implementation
        try await OpenAICompatibleHelper.generateText(
            request: request,
            modelId: self.modelId,
            baseURL: self.baseURL!,
            apiKey: self.apiKey ?? "",
            providerName: "OpenAICompatible",
            additionalHeaders: self.additionalHeaders,
            extraBody: self.extraBody?.mapValues { $0.rawValue },
            session: self.session,
        )
    }

    public func streamText(request: ProviderRequest) async throws -> AsyncThrowingStream<TextStreamDelta, Error> {
        // Use OpenAI-compatible streaming implementation
        try await OpenAICompatibleHelper.streamText(
            request: request,
            modelId: self.modelId,
            baseURL: self.baseURL!,
            apiKey: self.apiKey ?? "",
            providerName: "OpenAICompatible",
            additionalHeaders: self.additionalHeaders,
            extraBody: self.extraBody?.mapValues { $0.rawValue },
            session: self.session,
        )
    }
}
