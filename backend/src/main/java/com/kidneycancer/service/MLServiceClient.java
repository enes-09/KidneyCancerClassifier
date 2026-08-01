package com.kidneycancer.service;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.core.io.ByteArrayResource;
import org.springframework.http.MediaType;
import org.springframework.http.client.MultipartBodyBuilder;
import org.springframework.stereotype.Service;
import org.springframework.web.multipart.MultipartFile;
import org.springframework.web.reactive.function.BodyInserters;
import org.springframework.web.reactive.function.client.WebClient;
import org.springframework.web.reactive.function.client.WebClientResponseException;

import java.time.Duration;
import java.util.Map;

/**
 * FastAPI ML Servisine HTTP çağrıları yapan istemci.
 * Spring Boot, bu servis aracılığıyla Python tarafına proxy yapar.
 */
@Service
public class MLServiceClient {

    private static final Logger log = LoggerFactory.getLogger(MLServiceClient.class);
    private final WebClient webClient;

    public MLServiceClient(@Value("${ml-service.base-url}") String baseUrl) {
        this.webClient = WebClient.builder()
                .baseUrl(baseUrl)
                .codecs(configurer -> configurer
                        .defaultCodecs()
                        .maxInMemorySize(512 * 1024 * 1024)) // 512MB buffer (büyük WSI)
                .build();
        log.info("✓ MLServiceClient başlatıldı. Hedef: {}", baseUrl);
    }

    /**
     * ML servisinin sağlık durumunu kontrol eder.
     */
    @SuppressWarnings("unchecked")
    public Map<String, Object> healthCheck() {
        try {
            return webClient.get()
                    .uri("/health")
                    .retrieve()
                    .bodyToMono(Map.class)
                    .timeout(Duration.ofSeconds(5))
                    .block();
        } catch (Exception e) {
            log.error("ML servisi erişilemiyor: {}", e.getMessage());
            return Map.of("status", "unreachable", "error", e.getMessage());
        }
    }

    /**
     * Kullanılabilir model konfigürasyonlarını listeler.
     */
    @SuppressWarnings("unchecked")
    public Map<String, Object> listModels() {
        return webClient.get()
                .uri("/models")
                .retrieve()
                .bodyToMono(Map.class)
                .timeout(Duration.ofSeconds(10))
                .block();
    }

    /**
     * Belirli bir model konfigürasyonunu yükler.
     */
    @SuppressWarnings("unchecked")
    public Map<String, Object> loadModel(String encoder, String normMethod) {
        MultipartBodyBuilder builder = new MultipartBodyBuilder();
        builder.part("encoder", encoder);
        builder.part("norm_method", normMethod);

        return webClient.post()
                .uri("/load-model")
                .contentType(MediaType.MULTIPART_FORM_DATA)
                .body(BodyInserters.fromMultipartData(builder.build()))
                .retrieve()
                .bodyToMono(Map.class)
                .timeout(Duration.ofSeconds(120)) // Model yükleme uzun sürebilir
                .block();
    }

    /**
     * Görüntü gönderip tahmin alır.
     */
    @SuppressWarnings("unchecked")
    public Map<String, Object> predict(MultipartFile file) throws Exception {
        MultipartBodyBuilder builder = new MultipartBodyBuilder();
        builder.part("file", new ByteArrayResource(file.getBytes()) {
            @Override
            public String getFilename() {
                return file.getOriginalFilename();
            }
        }).contentType(MediaType.IMAGE_PNG);

        return webClient.post()
                .uri("/predict")
                .contentType(MediaType.MULTIPART_FORM_DATA)
                .body(BodyInserters.fromMultipartData(builder.build()))
                .retrieve()
                .bodyToMono(Map.class)
                .timeout(Duration.ofMinutes(5))
                .block();
    }

    /**
     * Görüntü gönderip tahmin + heatmap alır.
     */
    @SuppressWarnings("unchecked")
    public Map<String, Object> predictWithHeatmap(MultipartFile file) throws Exception {
        MultipartBodyBuilder builder = new MultipartBodyBuilder();
        builder.part("file", new ByteArrayResource(file.getBytes()) {
            @Override
            public String getFilename() {
                return file.getOriginalFilename();
            }
        }).contentType(MediaType.IMAGE_PNG);

        return webClient.post()
                .uri("/predict-with-heatmap")
                .contentType(MediaType.MULTIPART_FORM_DATA)
                .body(BodyInserters.fromMultipartData(builder.build()))
                .retrieve()
                .bodyToMono(Map.class)
                .timeout(Duration.ofMinutes(10))  // Heatmap uzun sürebilir
                .block();
    }
}
