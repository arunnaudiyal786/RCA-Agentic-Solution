"""
Planning Agent - Analyzes Jira tickets and creates resolution plans
Uses historical data and CSV inspection results to generate actionable steps
"""

import asyncio
import json
import re
from typing import Dict, Any, List, Optional, Tuple
from datetime import datetime
import logging

from langchain_openai import ChatOpenAI
from langchain.prompts import ChatPromptTemplate
from langchain.schema import HumanMessage, SystemMessage
from langsmith import traceable

from .base_agent import BaseAgent
from ..core.state import AgentState, ResolutionPlan, ResolutionStep, OperationType
from ..services.vector_service import VectorService
from ..utils.embeddings_utils import generate_embedding

logger = logging.getLogger(__name__)

class PlanningAgent(BaseAgent):
    """Planning agent that creates resolution plans based on historical context"""
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        
        # Import settings here to get the API key
        from config import settings
        
        self.llm = ChatOpenAI(
            model="gpt-4",
            temperature=0.1,
            max_tokens=2000,
            openai_api_key=settings.openai_api_key
        )
        self.vector_service = VectorService(config)
        self.setup_prompts()
    
    def setup_prompts(self):
        """Setup LangChain prompts for planning tasks"""
        
        self.ticket_analysis_prompt = ChatPromptTemplate.from_messages([
            ("system", """You are an expert data analyst specialized in CSV data management and Jira ticket analysis.
            
Your task is to analyze Jira tickets that request changes to CSV files and extract structured information.

Extract the following information:
1. Operation type (INSERT, UPDATE, DELETE, BULK_UPDATE, BULK_INSERT)
2. Target tables/CSV files mentioned
3. Specific data requirements and conditions
4. Business context and constraints
5. Risk assessment factors

Be precise and focus on actionable details that can guide automated CSV operations."""),
            
            ("human", """Analyze this Jira ticket and extract structured information:

Ticket ID: {ticket_id}
Summary: {summary}
Description: {description}
Type: {ticket_type}
Priority: {priority}

Please provide a detailed analysis in JSON format.""")
        ])
        
        self.plan_generation_prompt = ChatPromptTemplate.from_messages([
            ("system", """You are an expert automation engineer specializing in CSV data operations.

Create a detailed execution plan for the given ticket based on:
1. Ticket requirements analysis
2. Historical similar tickets and their resolutions
3. CSV file inspection results
4. Business rules and constraints

Your plan should include:
- Step-by-step execution sequence
- Risk assessment for each step
- Data validation requirements
- Rollback strategy
- Estimated impact (records affected)

Focus on safety, accuracy, and maintaining data integrity."""),
            
            ("human", """Create an execution plan for this ticket:

TICKET ANALYSIS:
{ticket_analysis}

HISTORICAL CONTEXT:
{historical_context}

CSV INSPECTION RESULTS:
{csv_inspection_results}

CSV METADATA:
{csv_metadata}

BUSINESS RULES:
{business_rules}

Provide a comprehensive execution plan in JSON format.""")
        ])
    
    @traceable
    async def execute(self, state: AgentState) -> AgentState:
        """Execute planning agent logic"""
        logger.info(f"Planning agent executing for ticket {state['jira_ticket'].get('ticket_id')}")
        
        try:
            # Step 1: Analyze the Jira ticket
            ticket_analysis = await self._analyze_ticket(state["jira_ticket"])
            
            # Step 2: Retrieve historical context
            historical_context = await self._retrieve_historical_context(
                state["jira_ticket"], 
                ticket_analysis
            )
            
            # Step 3: Generate resolution plan
            resolution_plan = await self._generate_resolution_plan(
                ticket_analysis=ticket_analysis,
                historical_context=historical_context,
                csv_metadata=state["csv_metadata"],
                business_rules=state["business_rules"],
                csv_inspection_results=state.get("csv_inspection_results", {})
            )
            
            # Step 4: Assess plan quality and confidence
            confidence_score = self._assess_plan_confidence(
                resolution_plan, 
                historical_context,
                ticket_analysis
            )
            
            # Update state
            state["resolution_plan"] = resolution_plan
            state["planning_confidence"] = confidence_score
            state["historical_tickets"] = historical_context.get("similar_tickets", [])
            state["planning_reasoning"] = ticket_analysis.get("reasoning", "")
            
            logger.info(f"Planning completed with confidence score: {confidence_score:.2f}")
            return state
            
        except Exception as e:
            logger.error(f"Planning agent failed: {str(e)}")
            raise
    
    @traceable
    async def _analyze_ticket(self, jira_ticket: Dict[str, Any]) -> Dict[str, Any]:
        """Analyze Jira ticket to extract structured requirements"""
        
        try:
            response = await self.llm.ainvoke(
                self.ticket_analysis_prompt.format_messages(
                    ticket_id=jira_ticket.get("ticket_id", ""),
                    summary=jira_ticket.get("summary", ""),
                    description=jira_ticket.get("description", ""),
                    ticket_type=jira_ticket.get("ticket_type", ""),
                    priority=jira_ticket.get("priority", "")
                )
            )
            
            # Parse LLM response
            analysis_text = response.content
            
            # Extract JSON from response if present
            json_match = re.search(r'\{.*\}', analysis_text, re.DOTALL)
            if json_match:
                try:
                    analysis = json.loads(json_match.group())
                except json.JSONDecodeError:
                    # Fallback to structured parsing
                    analysis = self._parse_analysis_fallback(analysis_text)
            else:
                analysis = self._parse_analysis_fallback(analysis_text)
            
            # Validate and enhance analysis
            analysis = self._validate_ticket_analysis(analysis, jira_ticket)
            
            logger.info("Ticket analysis completed successfully")
            return analysis
            
        except Exception as e:
            logger.error(f"Ticket analysis failed: {str(e)}")
            # Return fallback analysis
            return self._create_fallback_analysis(jira_ticket)
    
    @traceable
    async def _retrieve_historical_context(self, 
                                         jira_ticket: Dict[str, Any],
                                         ticket_analysis: Dict[str, Any]) -> Dict[str, Any]:
        """Retrieve similar historical tickets for context"""
        
        try:
            # Generate embedding for current ticket
            ticket_text = f"{jira_ticket.get('summary', '')} {jira_ticket.get('description', '')}"
            query_embedding = await generate_embedding(ticket_text)
            
            # Search for similar historical tickets
            similar_tickets = await self.vector_service.search_similar_tickets(
                query_embedding=query_embedding,
                filters={
                    "operation_type": ticket_analysis.get("operation_type"),
                    "affected_tables": ticket_analysis.get("target_tables", [])
                },
                top_k=5
            )
            
            # Extract resolution patterns
            resolution_patterns = self._extract_resolution_patterns(similar_tickets)
            
            context = {
                "similar_tickets": similar_tickets,
                "resolution_patterns": resolution_patterns,
                "confidence_indicators": self._analyze_historical_confidence(similar_tickets)
            }
            
            logger.info(f"Retrieved {len(similar_tickets)} similar historical tickets")
            return context
            
        except Exception as e:
            logger.error(f"Historical context retrieval failed: {str(e)}")
            return {"similar_tickets": [], "resolution_patterns": [], "confidence_indicators": {}}
    
    @traceable
    async def _generate_resolution_plan(self,
                                      ticket_analysis: Dict[str, Any],
                                      historical_context: Dict[str, Any],
                                      csv_metadata: Dict[str, Dict[str, Any]],
                                      business_rules: Dict[str, Any],
                                      csv_inspection_results: Dict[str, Any]) -> ResolutionPlan:
        """Generate detailed resolution plan"""
        
        try:
            # Prepare context for LLM
            context_data = {
                "ticket_analysis": json.dumps(ticket_analysis, indent=2),
                "historical_context": json.dumps({
                    "similar_tickets": historical_context.get("similar_tickets", [])[:3],  # Limit context size
                    "resolution_patterns": historical_context.get("resolution_patterns", [])
                }, indent=2),
                "csv_inspection_results": json.dumps(csv_inspection_results, indent=2),
                "csv_metadata": json.dumps(csv_metadata, indent=2),
                "business_rules": json.dumps(business_rules, indent=2)
            }
            
            response = await self.llm.ainvoke(
                self.plan_generation_prompt.format_messages(**context_data)
            )
            
            # Parse plan from LLM response
            plan_text = response.content
            
            # Extract JSON plan
            json_match = re.search(r'\{.*\}', plan_text, re.DOTALL)
            if json_match:
                try:
                    plan_data = json.loads(json_match.group())
                except json.JSONDecodeError:
                    plan_data = self._create_fallback_plan(ticket_analysis)
            else:
                plan_data = self._create_fallback_plan(ticket_analysis)
            
            # Convert to ResolutionPlan structure
            resolution_plan = self._structure_resolution_plan(plan_data, ticket_analysis)
            
            logger.info(f"Generated resolution plan with {len(resolution_plan['steps'])} steps")
            return resolution_plan
            
        except Exception as e:
            logger.error(f"Plan generation failed: {str(e)}")
            return self._create_fallback_plan(ticket_analysis)
    
    def _structure_resolution_plan(self, 
                                 plan_data: Dict[str, Any],
                                 ticket_analysis: Dict[str, Any]) -> ResolutionPlan:
        """Convert plan data to structured ResolutionPlan"""
        
        plan_id = f"plan_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        # Structure resolution steps
        steps = []
        raw_steps = plan_data.get("steps", [])
        
        for i, step_data in enumerate(raw_steps):
            step = ResolutionStep(
                step_id=f"step_{i+1}",
                description=step_data.get("description", f"Step {i+1}"),
                operation_type=OperationType(str(step_data.get("operation_type", "UPDATE")).lower()),
                target_table=step_data.get("target_table", ""),
                conditions=step_data.get("conditions", {}),
                data_changes=step_data.get("data_changes", {}),
                validation_rules=step_data.get("validation_rules", []),
                risk_level=step_data.get("risk_level", "medium"),
                estimated_records_affected=step_data.get("estimated_records_affected", 1)
            )
            steps.append(step)
        
        return ResolutionPlan(
            plan_id=plan_id,
            summary=plan_data.get("summary", "Automated resolution plan"),
            confidence_score=plan_data.get("confidence_score", 0.7),
            historical_matches=plan_data.get("historical_matches", []),
            steps=steps,
            risks=plan_data.get("risks", []),
            rollback_strategy=plan_data.get("rollback_strategy", "Restore from backup"),
            estimated_duration=plan_data.get("estimated_duration", 10),
            requires_approval=plan_data.get("requires_approval", True)
        )
    
    def _assess_plan_confidence(self,
                              resolution_plan: ResolutionPlan,
                              historical_context: Dict[str, Any],
                              ticket_analysis: Dict[str, Any]) -> float:
        """Assess confidence in the generated plan"""
        
        confidence_factors = []
        
        # Historical match quality
        similar_tickets = historical_context.get("similar_tickets", [])
        if similar_tickets:
            # High confidence if we have very similar historical tickets
            max_similarity = max(ticket.get("similarity_score", 0) for ticket in similar_tickets)
            confidence_factors.append(max_similarity * 0.4)
        else:
            confidence_factors.append(0.2)  # Lower confidence without historical context
        
        # Ticket clarity
        clarity_score = self._assess_ticket_clarity(ticket_analysis)
        confidence_factors.append(clarity_score * 0.3)
        
        # Plan complexity (simpler plans are more reliable)
        complexity_penalty = min(len(resolution_plan["steps"]) * 0.1, 0.3)
        confidence_factors.append((1.0 - complexity_penalty) * 0.2)
        
        # Risk assessment
        high_risk_steps = [step for step in resolution_plan["steps"] if step["risk_level"] == "high"]
        risk_penalty = len(high_risk_steps) * 0.1
        confidence_factors.append((1.0 - min(risk_penalty, 0.5)) * 0.1)
        
        final_confidence = sum(confidence_factors)
        return max(0.1, min(1.0, final_confidence))
    
    def _assess_ticket_clarity(self, ticket_analysis: Dict[str, Any]) -> float:
        """Assess how clearly the ticket specifies requirements"""
        
        clarity_score = 0.5  # Base score
        
        # Check for specific operation type
        if ticket_analysis.get("operation_type"):
            clarity_score += 0.2
        
        # Check for specific target tables
        if ticket_analysis.get("target_tables"):
            clarity_score += 0.2
        
        # Check for specific data requirements
        if ticket_analysis.get("data_requirements"):
            clarity_score += 0.1
        
        return min(1.0, clarity_score)
    
    def _extract_resolution_patterns(self, similar_tickets: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Extract common resolution patterns from similar tickets"""
        
        patterns = []
        
        for ticket in similar_tickets:
            resolution = ticket.get("resolution", "")
            if resolution:
                pattern = {
                    "ticket_id": ticket.get("ticket_id"),
                    "operation_type": ticket.get("operation_type"),
                    "resolution_steps": self._extract_steps_from_resolution(resolution),
                    "success_indicators": ticket.get("verification_steps", ""),
                    "similarity_score": ticket.get("similarity_score", 0)
                }
                patterns.append(pattern)
        
        return patterns
    
    def _extract_steps_from_resolution(self, resolution_text: str) -> List[str]:
        """Extract action steps from resolution description"""
        
        # Simple pattern extraction - in production, this would be more sophisticated
        steps = []
        
        # Look for numbered steps or bullet points
        step_patterns = [
            r'\d+\.\s+([^\.]+)',  # "1. Step description"
            r'-\s+([^-]+)',       # "- Step description"
            r'•\s+([^•]+)'        # "• Step description"
        ]
        
        for pattern in step_patterns:
            matches = re.findall(pattern, resolution_text)
            if matches:
                steps.extend([match.strip() for match in matches])
                break
        
        # If no structured steps found, split by sentences
        if not steps:
            sentences = re.split(r'[.!?]+', resolution_text)
            steps = [s.strip() for s in sentences if len(s.strip()) > 10]
        
        return steps[:5]  # Limit to 5 steps
    
    def _analyze_historical_confidence(self, similar_tickets: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Analyze confidence indicators from historical data"""
        
        if not similar_tickets:
            return {"overall_confidence": 0.3, "indicators": []}
        
        # Analyze success patterns
        successful_tickets = [t for t in similar_tickets if t.get("status") in ["Resolved", "Closed"]]
        success_rate = len(successful_tickets) / len(similar_tickets)
        
        # Analyze resolution times
        resolution_times = []
        for ticket in similar_tickets:
            if ticket.get("resolved_date") and ticket.get("created_date"):
                # In a real implementation, would calculate actual duration
                resolution_times.append(1)  # Placeholder
        
        avg_resolution_time = sum(resolution_times) / len(resolution_times) if resolution_times else 0
        
        return {
            "overall_confidence": success_rate * 0.8 + 0.2,
            "success_rate": success_rate,
            "average_resolution_time": avg_resolution_time,
            "indicators": [
                f"Historical success rate: {success_rate:.1%}",
                f"Similar tickets found: {len(similar_tickets)}",
                f"Average resolution time: {avg_resolution_time:.1f} days"
            ]
        }
    
    # Fallback methods for error handling
    
    def _parse_analysis_fallback(self, analysis_text: str) -> Dict[str, Any]:
        """Fallback ticket analysis parsing"""
        
        # Extract basic information using regex patterns
        operation_patterns = {
            "insert": r"(add|insert|create|new)",
            "update": r"(update|change|modify|edit)",
            "delete": r"(delete|remove)",
            "bulk_update": r"(bulk|batch|multiple).*update"
        }
        
        analysis = {
            "operation_type": "UPDATE",  # Default
            "target_tables": [],
            "data_requirements": {},
            "risk_factors": [],
            "reasoning": "Fallback analysis"
        }
        
        text_lower = analysis_text.lower()
        
        # Detect operation type
        for op_type, pattern in operation_patterns.items():
            if re.search(pattern, text_lower):
                analysis["operation_type"] = op_type.upper()
                break
        
        # Extract table names (common CSV file patterns)
        table_patterns = [
            r"(employees?|staff|personnel)",
            r"(projects?|proj)",
            r"(tasks?|issues?|tickets?)"
        ]
        
        for pattern in table_patterns:
            if re.search(pattern, text_lower):
                table_name = re.search(pattern, text_lower).group(1)
                if table_name.endswith('s'):
                    analysis["target_tables"].append(table_name)
                else:
                    analysis["target_tables"].append(table_name + 's')
        
        return analysis
    
    def _validate_ticket_analysis(self, 
                                analysis: Dict[str, Any], 
                                jira_ticket: Dict[str, Any]) -> Dict[str, Any]:
        """Validate and enhance ticket analysis"""
        
        # Ensure required fields exist
        required_fields = ["operation_type", "target_tables", "data_requirements"]
        for field in required_fields:
            if field not in analysis:
                analysis[field] = [] if field == "target_tables" else {}
        
        # Map operation type to enum values
        op_mapping = {
            "add": "INSERT",
            "create": "INSERT", 
            "new": "INSERT",
            "update": "UPDATE",
            "change": "UPDATE",
            "modify": "UPDATE",
            "delete": "DELETE",
            "remove": "DELETE"
        }
        
        current_op = str(analysis.get("operation_type", "")).lower()
        analysis["operation_type"] = op_mapping.get(current_op, "UPDATE")
        
        # Ensure target_tables is populated from ticket if empty
        if not analysis["target_tables"]:
            affected_tables = jira_ticket.get("affected_tables", "")
            if affected_tables:
                analysis["target_tables"] = [t.strip() for t in affected_tables.split(",")]
        
        return analysis
    
    def _create_fallback_analysis(self, jira_ticket: Dict[str, Any]) -> Dict[str, Any]:
        """Create fallback analysis when LLM fails"""
        
        return {
            "operation_type": jira_ticket.get("operation_type", "UPDATE"),
            "target_tables": jira_ticket.get("affected_tables", "").split(",") if jira_ticket.get("affected_tables") else ["employees"],
            "data_requirements": {
                "summary": jira_ticket.get("summary", ""),
                "description": jira_ticket.get("description", "")
            },
            "risk_factors": ["Unknown requirements due to analysis failure"],
            "reasoning": "Fallback analysis - manual review required"
        }
    
    def _create_fallback_plan(self, ticket_analysis: Dict[str, Any]) -> ResolutionPlan:
        """Create fallback plan when plan generation fails"""
        
        plan_id = f"fallback_plan_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        # Create basic step based on operation type
        operation_type = ticket_analysis.get("operation_type", "UPDATE")
        target_tables = ticket_analysis.get("target_tables", ["employees"])
        
        fallback_step = ResolutionStep(
            step_id="step_1",
            description=f"Manual {str(operation_type).lower()} operation on {', '.join(target_tables)}",
            operation_type=OperationType(str(operation_type).lower()),
            target_table=target_tables[0] if target_tables else "employees",
            conditions={},
            data_changes=ticket_analysis.get("data_requirements", {}),
            validation_rules=["manual_validation_required"],
            risk_level="high",
            estimated_records_affected=1
        )
        
        return ResolutionPlan(
            plan_id=plan_id,
            summary="Fallback plan - requires manual review",
            confidence_score=0.3,
            historical_matches=[],
            steps=[fallback_step],
            risks=["Plan generation failed", "Manual intervention required"],
            rollback_strategy="Manual rollback required",
            estimated_duration=30,
            requires_approval=True
        )