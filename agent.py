"""Travel planner agent (extracted from travel-planner.ipynb)."""
from dotenv import load_dotenv

load_dotenv()  # must run before TavilyClient() so it can read TAVILY_API_KEY

from datetime import date, timedelta
from typing import TypedDict
from langchain_openrouter import ChatOpenRouter
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_ollama import ChatOllama
from langgraph.graph import START, StateGraph, END
from pydantic import BaseModel, Field

model = ChatOllama(model="gpt-oss", temperature=0)

class TripRequest(BaseModel):
    origin:str = Field(description='City of departure.')
    destination:str = Field(description='Destination of Trip')
    trip_length:int = Field(description='Length of trip in days. Number of nights = Days - 1')
    date:str = Field(description='Date on which user prefer to start trip.')
    travellers: int = Field(description='Number of travellers.')
    budget: int = Field(description="Budget of overall trip including all travellers in INR.")

class FeasibilityRequest(BaseModel):
    should_proceed:bool = Field(description='If user budget is more than minimum budget then will return true or else false.')

class TravelState(TypedDict):
    user_messages: str
    trip_details: TripRequest
    flight_results: str
    hotel_results: str
    weather_data:str
    activities: str
    cost_breakdown:str
    itinerary: str
    feasibility_check: bool
    feasibility_response:str

from tavily import TavilyClient
tavily_client = TavilyClient()

@tool
def web_search(query:str) -> dict:
    """Search the web for information"""
    response = tavily_client.search(query)
    return {'response': response}

tools = [web_search]
llm1 = model.with_structured_output(TripRequest, method='json_schema')
llm2 = model.with_structured_output(FeasibilityRequest, method="json_schema")


def intake_agent(state: TravelState):
    """Parse free-text request into a structured TripRequest."""

    prompt = f"""
    Extract trip details from the user's request.

    Instructions:
    - If budget is missing, assume a reasonable mid-range INR amount.
    - If date is not mentioned, assume a suitable future date
      according to the destination and month, if given.
    - Budget must be the overall trip budget in INR.
    - Return only valid JSON matching the requested schema.

    User request:
    {state["user_messages"]}

    Today's date: {date.today().isoformat()} in YYYY-MM-DD.
    """

    trip = llm1.invoke(prompt)
    print(trip)
    return {'trip_details': trip}


search_agent = create_agent(
    model=model,
    tools=tools
)

def search_and_answer(prompt):
    response = search_agent.invoke({
        "messages": [
            {"role": "user", "content": prompt}
        ]
    })

    return response["messages"][-1].content

def feasibility_checker(state: TravelState):
    """Check if the user input is feasible and only allow to proceed if feasible."""
    prompt = (
        f"For the given trip details get minimum budget required for the trip according to "
        f"trip length, destination and number of people travelling. Search for web for required details. "
        f"Compare minimum budget required with user budget. If user budget is greater return True or return False. "
        f"Data: {state['trip_details']}"
    )
    result = search_and_answer(prompt)
    required_response = llm2.invoke(result)
    print(required_response)

    is_feasible = required_response.should_proceed
    if not is_feasible:
        return {
            "feasibility_check": False,
            "feasibility_response": "Your budget is below the minimum estimated cost for this trip. Please increase your budget or adjust your trip duration."
        }

    return {"feasibility_check": True,
            'feasibility_response':'You can proceed with the current budget.'}

def feasibility_condition(state: TravelState):
    if state.get("feasibility_check"):
        return ["flight_agent", "hotel_agent", "activity_agent", "weather_agent"]
    return 'non_feasible_writer'

def weather_data(state:TravelState):
    response = search_and_answer(f'For give data related to trip, generate a query and search web for weather data at the destination at given date. The query should be such that it will help travellers to pack clothes and other trip requirements according to weather. Data: {state['trip_details']}. For the query response generate output such that it will help in packing for travellers.')
    print(f'Weather data response: {response}')
    return {'weather_data':response}

def hotel_agent(state: TravelState):
    trip = state["trip_details"]

    prompt = f"""
    Find hotels in {trip.destination} for this trip using web search.

    Check-in: {trip.date}
    Check-out: Calculate using {trip.trip_length} total days.
    Travellers: {trip.travellers}
    Currency: INR

    For each hotel, find:
    - Hotel name and location
    - Price per room per night in INR
    - Maximum persons per room
    - Number of rooms required for {trip.travellers} travellers
    - Total hotel price for the entire stay
    - Breakfast inclusion, if known
    - Source URL

    IMPORTANT:
    - Clearly distinguish price per room from price per person.
    - Calculate required rooms using ceiling(travellers / persons per room).
    - Total hotel cost = price per room per night * rooms required * nights.
    - Do not assume that one room accommodates everyone.
    - Do not invent prices or occupancy information.
    - If information is unavailable, mark it as "Unknown".

    Return multiple hotel options in a structured list.
    Show both per-room nightly prices and total stay prices.
    """

    response = search_and_answer(prompt)
    print(f"Hotel agent response: {response}")
    return {"hotel_results": response}

def activities_agent(state: TravelState):
    trip = state["trip_details"]

    prompt = f"""
    Find popular activities and attractions in {trip.destination}.

    Trip date: {trip.date}
    Trip duration: {trip.trip_length} days
    Number of travellers: {trip.travellers}
    Currency: INR

    Include both free and paid activities.

    For each activity provide:
    - Activity name
    - Location
    - Price per person in INR
    - Whether the price is per person or for the entire group
    - Total price for {trip.travellers} travellers
    - Whether advance booking is required
    - Source URL

    IMPORTANT:
    - Free activities must have a price of ₹0.
    - For per-person prices, multiply by the number of travellers.
    - For group prices, do not multiply by the number of travellers.
    - Do not invent prices.
    - Mark unavailable prices as "Unknown".

    Return the results in a structured list.
    """

    response = search_and_answer(prompt)
    print(f"Activities agent response: {response}")
    return {"activities": response}

def flight_agent(state: TravelState):
    trip = state["trip_details"]

    departure_date = date.fromisoformat(trip.date)
    return_date = departure_date + timedelta(days=trip.trip_length - 1)

    prompt = f"""
    You are an expert flight-search travel agent.

    Find suitable flights for this trip using web search.

    TRIP DETAILS:
    - Origin: {trip.origin}
    - Destination: {trip.destination}
    - Departure date: {departure_date}
    - Return date: {return_date}
    - Travellers: {trip.travellers}
    - Currency: INR

    IMPORTANT INSTRUCTIONS:

    1. Search for TWO separate journeys:
       A. Outbound flight: {trip.origin} to {trip.destination} on {departure_date}.
       B. Return flight: {trip.destination} to {trip.origin} on {return_date}.

    2. For each flight, provide:
       - Airline
       - Departure and arrival airports
       - Flight date
       - Fare per person in INR
       - Flight duration
       - Number of stops
       - Source URL, if available

    3. Calculate the combined round-trip fare:
       - Outbound fare per person
       - Return fare per person
       - Round-trip fare per person = outbound + return
       - Total for all travellers = round-trip fare per person * {trip.travellers}

    4. Do not confuse one-way fares with round-trip fares.
       If a result already represents a round-trip fare, do not add
       another return fare to it.

    5. Search for fares for the exact dates. If exact-date fares are
       unavailable, clearly label nearby-date fares as alternatives.

    6. Never invent flight prices, airlines, schedules or availability.
       If a fare cannot be verified, write "Not available".

    7. Prefer economical flights while considering duration and stops.

    OUTPUT FORMAT:

    Return a list of flight options. Each option must contain:
    - airline
    - outbound_date
    - outbound_fare_per_person
    - outbound_duration
    - outbound_stops
    - return_date
    - return_fare_per_person
    - return_duration
    - return_stops
    - round_trip_fare_per_person
    - total_round_trip_fare_for_all_travellers
    - source_urls

    Include a short comparison and identify the best-value option.
    Clearly distinguish per-person fares from group totals.

    """
    response = search_and_answer(prompt)
    print(f"Flight agent response: {response}")
    return {"flight_results": response}

def cost_breakdown(state: TravelState):
    trip = state["trip_details"]

    prompt = f"""
    You are an expert travel budget calculator.

    Calculate the complete estimated trip cost using ONLY the
    prices and information provided below.

    TRIP DETAILS:
    - Origin: {trip.origin}
    - Destination: {trip.destination}
    - Number of travellers: {trip.travellers}
    - Trip duration: {trip.trip_length} days
    - Hotel nights: {trip.trip_length - 1}
    - Total group budget: ₹{trip.budget}

    FLIGHT RESULTS:
    {state["flight_results"]}

    HOTEL RESULTS:
    {state["hotel_results"]}

    ACTIVITIES:
    {state["activities"]}

    CALCULATION RULES:

    1. FLIGHT COST:
       - Identify the outbound fare per person.
       - Identify the return fare per person.
       - Round-trip fare per person = outbound + return.
       - Total flight cost = round-trip fare per person * number of travellers.
       - If the supplied fare is already round-trip, do not add it twice.
       - Never multiply an already calculated group total by travellers again.

    2. HOTEL COST:
       - Identify the price per room per night.
       - Identify how many people can stay in each room.
       - Required rooms = ceiling(number of travellers / people per room).
       - Hotel cost = price per room per night * required rooms * number of nights.
       - Do not multiply the room price by travellers if it is already
         a per-room price.
       - If room occupancy or price is unavailable, state that clearly.

    3. ACTIVITY COST:
       - For per-person activities:
         Total = price per person * number of travellers.
       - For group activities:
         Use the total group price without multiplying by travellers.
       - Free activities have a cost of ₹0.
       - Do not count the same activity more than once.

    4. TOTAL COST:
       - Total flight cost = outbound + return for all travellers.
       - Total hotel cost = all required rooms for all nights.
       - Total activity cost = all activities for all travellers.
       - Estimated trip cost = flight + hotel + activities.
       - Budget remaining = group budget - estimated trip cost.

    5. IMPORTANT:
       - All final amounts must be in INR.
       - Clearly label every amount as per-person or group total.
       - Never confuse per-room, per-person and per-group prices.
       - Do not invent missing prices.
       - If a cost cannot be calculated, mark it as "Unknown".
       - Do not silently treat missing costs as zero.
       - Show the arithmetic for every calculation.
       - Do not double-count any expense.

    OUTPUT FORMAT:

    A. FLIGHT COST
       Outbound fare per person:
       Return fare per person:
       Round-trip fare per person:
       Number of travellers:
       Total flight cost for all travellers:

    B. HOTEL COST
       Price per room per night:
       People per room:
       Number of rooms required:
       Number of nights:
       Total hotel cost:

    C. ACTIVITIES COST
       Activity-wise cost per person:
       Activity-wise group cost:
       Total activities cost for all travellers:

    D. FINAL COST SUMMARY
       Flight cost for all travellers:
       Hotel cost for all travellers:
       Activities cost for all travellers:
       Total estimated cost for the entire group:
       Estimated cost per person:
       Overall group budget:
       Budget remaining:
       Budget status: Within budget / Over budget / Cannot determine

    E. COST FORMULAS
       Show the calculation used for each category.

    Make sure the estimated cost per person is:
       Total estimated group cost / number of travellers.

    The final group total must NOT be confused with the per-person cost.
    """

    cost_calculation = model.invoke(prompt)
    response = cost_calculation.content

    print(f"Cost breakdown: {response}")
    return {"cost_breakdown": response}

def itinerary_writer(state:TravelState):
    message = model.invoke(f"""You are a senior travel planner. Write a friendly, practical day-by-day itinerary in Markdown. Include: trip overview, flight & hotel summary, weather/packing, a Day 1..N plan (morning/afternoon/evening) using the chosen activities and cost. Trip Details: {state['trip_details']}, Cost Breakdown: {state['cost_breakdown']}, Flight details: {state['flight_results']}, Hotel Details: {state['hotel_results']}, Weather data: {state['weather_data']}, Activities data: {state['activities']}.""")
    response = message.content
    return {'itinerary': response}

def non_feasible_writer(state:TravelState):
    prompt = f'Write a message to user according to feasibility response. The message will be displayed of agent ui. It should be small just telling the reason why the user request is not feasible. Feasibility Response: {state['feasibility_response']}'
    response = model.invoke(prompt)
    return {'itinerary': response.content}

builder = StateGraph(TravelState)
builder.add_node("intake", intake_agent)
builder.add_node('feasibility_checker', feasibility_checker)
builder.add_node("flight_agent", flight_agent)
builder.add_node("hotel_agent", hotel_agent)
builder.add_node("activity_agent", activities_agent)
builder.add_node("weather_agent", weather_data)
builder.add_node("cost_breakdown", cost_breakdown)
builder.add_node("itinerary_writer", itinerary_writer)
builder.add_node('non_feasible_writer', non_feasible_writer)

builder.add_edge(START, 'intake')
builder.add_edge('intake', 'feasibility_checker')
builder.add_conditional_edges('feasibility_checker', feasibility_condition, ["flight_agent", "hotel_agent", "activity_agent", "weather_agent", 'non_feasible_writer'])
for agent in ("flight_agent", "hotel_agent", "activity_agent", "weather_agent"):
    builder.add_edge(agent, "cost_breakdown")
builder.add_edge('cost_breakdown', 'itinerary_writer')
builder.add_edge('non_feasible_writer', END)
builder.add_edge('itinerary_writer', END)

agent = builder.compile()
