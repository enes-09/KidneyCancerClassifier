package com.kidneycancer.controller;

import com.kidneycancer.service.MLServiceClient;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.*;
import org.springframework.web.multipart.MultipartFile;

import java.util.Map;

/**
 * Böbrek Kanseri Sınıflandırma REST API Controller.
 * React frontend bu endpoint'lerle iletişim kurar.
 */
@RestController
@RequestMapping("/api")
public class AnalysisController {

    private static final Logger log = LoggerFactory.getLogger(AnalysisController.class);
    private final MLServiceClient mlService;

    public AnalysisController(MLServiceClient mlService) {
        this.mlService = mlService;
    }

    /**
     * GET /api/health — Tüm servislerin sağlık durumu
     */
    @GetMapping("/health")
    public ResponseEntity<Map<String, Object>> health() {
        Map<String, Object> mlHealth = mlService.healthCheck();
        return ResponseEntity.ok(Map.of(
                "backend", "healthy",
                "ml_service", mlHealth
        ));
    }

    /**
     * GET /api/models — Kullanılabilir model konfigürasyonları
     */
    @GetMapping("/models")
    public ResponseEntity<Map<String, Object>> listModels() {
        try {
            return ResponseEntity.ok(mlService.listModels());
        } catch (Exception e) {
            log.error("Model listesi alınamadı: {}", e.getMessage());
            return ResponseEntity.internalServerError()
                    .body(Map.of("error", "ML servisi erişilemiyor: " + e.getMessage()));
        }
    }

    /**
     * POST /api/load-model — Belirli bir modeli yükle
     * Body: { "encoder": "resnet50", "normMethod": "none" }
     */
    @PostMapping("/load-model")
    public ResponseEntity<Map<String, Object>> loadModel(@RequestBody Map<String, String> request) {
        String encoder = request.get("encoder");
        String normMethod = request.get("normMethod");

        if (encoder == null || normMethod == null) {
            return ResponseEntity.badRequest()
                    .body(Map.of("error", "encoder ve normMethod alanları zorunludur."));
        }

        try {
            log.info("→ Model yükleniyor: {} + {}", encoder, normMethod);
            Map<String, Object> result = mlService.loadModel(encoder, normMethod);
            log.info("✓ Model yüklendi: {}", result);
            return ResponseEntity.ok(result);
        } catch (Exception e) {
            log.error("Model yükleme hatası: {}", e.getMessage());
            return ResponseEntity.internalServerError()
                    .body(Map.of("error", "Model yüklenemedi: " + e.getMessage()));
        }
    }

    /**
     * POST /api/predict — Görüntü yükle, tahmin al
     * Multipart form-data: file=@image.png
     */
    @PostMapping("/predict")
    public ResponseEntity<Map<String, Object>> predict(@RequestParam("file") MultipartFile file) {
        if (file.isEmpty()) {
            return ResponseEntity.badRequest()
                    .body(Map.of("error", "Dosya boş."));
        }

        try {
            log.info("→ Tahmin isteği: {} ({} bytes)", file.getOriginalFilename(), file.getSize());
            Map<String, Object> result = mlService.predict(file);
            log.info("✓ Tahmin tamamlandı: {}", result.get("predicted_class"));
            return ResponseEntity.ok(result);
        } catch (Exception e) {
            log.error("Tahmin hatası: {}", e.getMessage(), e);
            return ResponseEntity.internalServerError()
                    .body(Map.of("error", "Tahmin sırasında hata: " + e.getMessage()));
        }
    }

    /**
     * POST /api/predict-with-heatmap — Görüntü yükle, tahmin + heatmap al
     * Multipart form-data: file=@image.png
     */
    @PostMapping("/predict-with-heatmap")
    public ResponseEntity<Map<String, Object>> predictWithHeatmap(@RequestParam("file") MultipartFile file) {
        if (file.isEmpty()) {
            return ResponseEntity.badRequest()
                    .body(Map.of("error", "Dosya boş."));
        }

        try {
            log.info("→ Tahmin + Heatmap isteği: {} ({} bytes)", file.getOriginalFilename(), file.getSize());
            Map<String, Object> result = mlService.predictWithHeatmap(file);
            log.info("✓ Tahmin + Heatmap tamamlandı: {} ({}s)",
                    result.get("predicted_class"), result.get("total_time_seconds"));
            return ResponseEntity.ok(result);
        } catch (Exception e) {
            log.error("Tahmin + Heatmap hatası: {}", e.getMessage(), e);
            return ResponseEntity.internalServerError()
                    .body(Map.of("error", "Tahmin + Heatmap sırasında hata: " + e.getMessage()));
        }
    }
}
