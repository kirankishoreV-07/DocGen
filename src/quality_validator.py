"""
Quality validation system for generated API documentation.
Assesses completeness, accuracy, and usefulness of documentation.
"""

import re
import json
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
from pathlib import Path

from models.schema import GeneratedDoc, DocSection, Symbol


@dataclass
class QualityMetric:
    """Quality assessment metric."""
    name: str
    score: float  # 0.0 to 1.0
    details: str
    weight: float = 1.0


@dataclass
class ValidationReport:
    """Complete validation report for documentation."""
    overall_score: float
    metrics: List[QualityMetric]
    recommendations: List[str]
    symbol_name: str
    

class DocumentationValidator:
    """Validates quality of generated documentation."""
    
    def __init__(self):
        self.min_description_length = 50
        self.min_example_lines = 3
        
    def validate_documentation(self, doc: GeneratedDoc, symbol: Symbol) -> ValidationReport:
        """Validate a complete documentation object."""
        metrics = []
        
        # Check description quality
        desc_metric = self._validate_description(doc, symbol)
        metrics.append(desc_metric)
        
        # Check parameter documentation
        param_metric = self._validate_parameters(doc, symbol)
        metrics.append(param_metric)
        
        # Check examples
        example_metric = self._validate_examples(doc)
        metrics.append(example_metric)
        
        # Check completeness
        completeness_metric = self._validate_completeness(doc, symbol)
        metrics.append(completeness_metric)
        
        # Check readability
        readability_metric = self._validate_readability(doc)
        metrics.append(readability_metric)
        
        # Calculate overall score
        weighted_score = sum(m.score * m.weight for m in metrics)
        total_weight = sum(m.weight for m in metrics)
        overall_score = weighted_score / total_weight if total_weight > 0 else 0.0
        
        # Generate recommendations
        recommendations = self._generate_recommendations(metrics, symbol)
        
        return ValidationReport(
            overall_score=overall_score,
            metrics=metrics,
            recommendations=recommendations,
            symbol_name=symbol.name
        )
    
    def _validate_description(self, doc: GeneratedDoc, symbol: Symbol) -> QualityMetric:
        """Validate the main description quality."""
        description_sections = [s for s in doc.sections if s.name == "description"]
        
        if not description_sections:
            return QualityMetric(
                name="description_quality",
                score=0.0,
                details="No description section found",
                weight=2.0
            )
        
        desc_content = description_sections[0].content
        score = 0.0
        issues = []
        
        # Check length
        if len(desc_content) < self.min_description_length:
            issues.append(f"Too short ({len(desc_content)} chars)")
        else:
            score += 0.3
            
        # Check if it's just a signature repetition
        if symbol.name.lower() in desc_content.lower():
            score += 0.2
        else:
            issues.append("Doesn't mention function name")
            
        # Check for meaningful content (not just placeholders)
        placeholder_patterns = [
            r'\[.*?\]',  # [placeholder text]
            r'explain.*?what.*?does',  # "explain what this does"
            r'describe.*?what.*?does',  # template language
        ]
        
        has_placeholders = any(re.search(pattern, desc_content.lower()) 
                              for pattern in placeholder_patterns)
        
        if not has_placeholders:
            score += 0.3
        else:
            issues.append("Contains placeholder text")
            
        # Check for technical details
        if any(word in desc_content.lower() for word in 
               ['parameter', 'return', 'function', 'method', 'class']):
            score += 0.2
            
        details = f"Length: {len(desc_content)} chars. " + "; ".join(issues) if issues else "Good description"
        
        return QualityMetric(
            name="description_quality",
            score=min(score, 1.0),
            details=details,
            weight=2.0
        )
    
    def _validate_parameters(self, doc: GeneratedDoc, symbol: Symbol) -> QualityMetric:
        """Validate parameter documentation."""
        if not symbol.parameters:
            return QualityMetric(
                name="parameter_documentation",
                score=1.0,
                details="No parameters to document",
                weight=1.5
            )
        
        param_sections = [s for s in doc.sections if "parameter" in s.name.lower()]
        
        if not param_sections:
            return QualityMetric(
                name="parameter_documentation",
                score=0.0,
                details="No parameter documentation found",
                weight=1.5
            )
        
        param_content = param_sections[0].content
        documented_params = set()
        
        # Find documented parameters
        for param in symbol.parameters:
            if param.name in param_content:
                documented_params.add(param.name)
        
        coverage = len(documented_params) / len(symbol.parameters)
        
        # Check for meaningful explanations
        has_explanations = not re.search(r'what.*?this.*?parameter.*?does', 
                                       param_content.lower())
        
        score = coverage * 0.7
        if has_explanations:
            score += 0.3
            
        details = f"Documented {len(documented_params)}/{len(symbol.parameters)} parameters"
        
        return QualityMetric(
            name="parameter_documentation",
            score=min(score, 1.0),
            details=details,
            weight=1.5
        )
    
    def _validate_examples(self, doc: GeneratedDoc) -> QualityMetric:
        """Validate code examples."""
        example_sections = [s for s in doc.sections if "example" in s.name.lower()]
        
        if not example_sections:
            return QualityMetric(
                name="example_quality",
                score=0.0,
                details="No examples found",
                weight=1.0
            )
        
        example_content = example_sections[0].content
        score = 0.0
        
        # Check for code blocks
        if "```" in example_content:
            score += 0.4
            
        # Check for realistic usage
        if "result =" in example_content or "print(" in example_content:
            score += 0.3
            
        # Check length (not just one line)
        lines = [line.strip() for line in example_content.split('\n') if line.strip()]
        if len(lines) >= self.min_example_lines:
            score += 0.3
            
        details = f"Example has {len(lines)} lines"
        
        return QualityMetric(
            name="example_quality",
            score=min(score, 1.0),
            details=details,
            weight=1.0
        )
    
    def _validate_completeness(self, doc: GeneratedDoc, symbol: Symbol) -> QualityMetric:
        """Check if documentation covers all important aspects."""
        expected_sections = ["description"]
        
        if symbol.parameters:
            expected_sections.append("parameters")
        if symbol.return_type and symbol.return_type != "None":
            expected_sections.append("returns")
        if symbol.exceptions:
            expected_sections.append("raises")
            
        existing_sections = {s.name.lower() for s in doc.sections}
        covered_sections = []
        
        for expected in expected_sections:
            if any(expected in existing for existing in existing_sections):
                covered_sections.append(expected)
        
        coverage = len(covered_sections) / len(expected_sections) if expected_sections else 1.0
        
        details = f"Covered {len(covered_sections)}/{len(expected_sections)} expected sections"
        
        return QualityMetric(
            name="completeness",
            score=coverage,
            details=details,
            weight=1.5
        )
    
    def _validate_readability(self, doc: GeneratedDoc) -> QualityMetric:
        """Assess readability and clarity."""
        all_content = " ".join(section.content for section in doc.sections)
        
        score = 0.0
        
        # Check sentence structure
        sentences = re.split(r'[.!?]+', all_content)
        avg_sentence_length = sum(len(s.split()) for s in sentences) / len(sentences) if sentences else 0
        
        if 10 <= avg_sentence_length <= 25:  # Good sentence length
            score += 0.3
            
        # Check for technical jargon balance
        technical_words = len(re.findall(r'\b(function|method|parameter|return|class|object|instance)\b', 
                                       all_content.lower()))
        total_words = len(all_content.split())
        
        if total_words > 0:
            tech_ratio = technical_words / total_words
            if 0.05 <= tech_ratio <= 0.15:  # Good balance
                score += 0.4
                
        # Check for clear structure
        if any(marker in all_content for marker in [':', '-', '```', '\n']):
            score += 0.3
            
        details = f"Avg sentence length: {avg_sentence_length:.1f} words"
        
        return QualityMetric(
            name="readability",
            score=min(score, 1.0),
            details=details,
            weight=1.0
        )
    
    def _generate_recommendations(self, metrics: List[QualityMetric], symbol: Symbol) -> List[str]:
        """Generate improvement recommendations."""
        recommendations = []
        
        for metric in metrics:
            if metric.score < 0.5:
                if metric.name == "description_quality":
                    recommendations.append("Improve description: Add more details about what the function does and when to use it")
                elif metric.name == "parameter_documentation":
                    recommendations.append("Document parameters: Explain what each parameter does and any constraints")
                elif metric.name == "example_quality":
                    recommendations.append("Add better examples: Include realistic usage examples with sample values")
                elif metric.name == "completeness":
                    recommendations.append("Complete missing sections: Add documentation for returns, exceptions, etc.")
                elif metric.name == "readability":
                    recommendations.append("Improve readability: Use clearer sentences and better structure")
        
        return recommendations


class BatchValidator:
    """Validates multiple documentation files."""
    
    def __init__(self):
        self.validator = DocumentationValidator()
    
    def validate_batch(self, docs: List[GeneratedDoc], symbols: List[Symbol]) -> Dict:
        """Validate a batch of documentation."""
        if len(docs) != len(symbols):
            raise ValueError("Number of docs and symbols must match")
            
        reports = []
        for doc, symbol in zip(docs, symbols):
            report = self.validator.validate_documentation(doc, symbol)
            reports.append(report)
        
        # Calculate batch metrics
        overall_scores = [r.overall_score for r in reports]
        batch_score = sum(overall_scores) / len(overall_scores) if overall_scores else 0.0
        
        # Count quality levels
        excellent = sum(1 for score in overall_scores if score >= 0.8)
        good = sum(1 for score in overall_scores if 0.6 <= score < 0.8)
        poor = sum(1 for score in overall_scores if score < 0.6)
        
        # Collect all recommendations
        all_recommendations = []
        for report in reports:
            all_recommendations.extend(report.recommendations)
        
        # Count common issues
        common_issues = {}
        for rec in all_recommendations:
            key = rec.split(':')[0] if ':' in rec else rec
            common_issues[key] = common_issues.get(key, 0) + 1
        
        return {
            "batch_score": batch_score,
            "total_documents": len(reports),
            "quality_distribution": {
                "excellent": excellent,
                "good": good, 
                "poor": poor
            },
            "individual_reports": reports,
            "common_issues": common_issues,
            "top_recommendations": sorted(common_issues.items(), 
                                        key=lambda x: x[1], reverse=True)[:5]
        }
    
    def save_validation_report(self, batch_results: Dict, output_path: str):
        """Save validation results to file."""
        # Convert reports to serializable format
        serializable_results = {
            "batch_score": batch_results["batch_score"],
            "total_documents": batch_results["total_documents"],
            "quality_distribution": batch_results["quality_distribution"],
            "common_issues": batch_results["common_issues"],
            "top_recommendations": batch_results["top_recommendations"],
            "individual_scores": [
                {
                    "symbol_name": report.symbol_name,
                    "overall_score": report.overall_score,
                    "metrics": [
                        {
                            "name": m.name,
                            "score": m.score,
                            "details": m.details,
                            "weight": m.weight
                        } for m in report.metrics
                    ],
                    "recommendations": report.recommendations
                } for report in batch_results["individual_reports"]
            ]
        }
        
        with open(output_path, 'w') as f:
            json.dump(serializable_results, f, indent=2)
        
        print(f"📊 Validation report saved to: {output_path}")
